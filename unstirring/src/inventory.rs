use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{BufRead as _, BufReader, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
};

use bytes::Bytes;
use futures::{Stream, TryStreamExt as _, stream};
use reqwest::{StatusCode, Url};
use serde::{Deserialize, Serialize};

use crate::{UnstirClient, image::print_image_bytes};

const BASE_INVENTORY: &str = "https://inventaris.onroerenderfgoed.be";
const BASE_IMAGES: &str = "https://beeldbank.onroerenderfgoed.be";
const TYPES: &str = "https://id.erfgoed.net/thesauri/erfgoedtypes/";
const PAGE: usize = 50;
/// The image bank sends at most this many photos per page.
pub const MAX_PHOTOS: usize = 50;
/// Long side unstir matches at. `large` has this size, but only exists when the
/// upload is at least as big; `full` is often ten times as many bytes.
const TARGET: u32 = 1024;

/// `bouwkundig erfgoed`
const ROOT: &str = "147";

static FILTERS: [(&str, &str); 2] = [
    ("omvang", "1"),     // Element
    ("discipline", "2"), // Bouwkundig
];

#[derive(Deserialize, Serialize, Debug)]
pub struct ErfgoedObject {
    id: u32,
    uri: String,
    naam: String,
    primaire_foto: Option<String>,
    locatie_samenvatting: Option<String>,
}

#[derive(Deserialize, Debug)]
struct Detail {
    kenmerkgroepen: Vec<Groep>,
}
#[derive(Deserialize, Debug)]
struct Groep {
    thesaurus: Vec<Term>,
}
#[derive(Deserialize, Debug)]
struct Term {
    uri: String,
    kenmerk: Kenmerk,
}
#[derive(Deserialize, Debug)]
struct Kenmerk {
    naam: String,
}

/// One photo in the image bank's list of an object.
#[derive(Deserialize)]
struct Photo {
    id: u32,
    #[serde(default)]
    images: Vec<Variant>,
    #[serde(default)]
    storage: Storage,
    /// `publiek`, or `metadata` when only the description is public.
    #[serde(default)]
    visibility: String,
}
#[derive(Deserialize)]
struct Variant {
    image_hash_bin: Option<String>,
}
/// The renditions the image bank has of a photo.
#[derive(Deserialize, Default)]
struct Storage {
    images: Vec<Rendition>,
}
#[derive(Deserialize)]
struct Rendition {
    object_key: String,
    mime: String,
    width: u32,
    height: u32,
}

impl Rendition {
    fn long_side(&self) -> u32 {
        self.width.max(self.height)
    }
}

impl Storage {
    /// The keys of the JPEG renditions, best first: those with a long side of
    /// at least [`TARGET`] from small to large, then the rest from large to
    /// small. `square` is a crop, and `original` loses a tie to the rendition
    /// made from it (and can be a TIFF).
    fn ranked(self) -> Vec<String> {
        let (mut big, mut small): (Vec<_>, Vec<_>) = self
            .images
            .into_iter()
            .filter(|r| r.mime == "image/jpeg" && r.object_key != "square")
            .partition(|r| r.long_side() >= TARGET);
        big.sort_by_key(|r| (r.long_side(), r.object_key == "original"));
        small.sort_by_key(|r| Reverse((r.long_side(), r.object_key != "original")));
        big.into_iter()
            .chain(small)
            .map(|r| r.object_key)
            .collect()
    }
}

impl Photo {
    /// Its id, image hash and the keys of the renditions to try, best first.
    fn parts(self) -> (u32, Option<String>, Vec<String>) {
        let hash = self.images.into_iter().next().and_then(|v| v.image_hash_bin);
        (self.id, hash, self.storage.ranked())
    }
}

fn not_found(error: &anyhow::Error) -> bool {
    error
        .chain()
        .filter_map(|cause| cause.downcast_ref::<reqwest::Error>())
        .any(|e| e.status() == Some(StatusCode::NOT_FOUND))
}

/// The first rendition in `keys` that the server has. The image bank's list
/// can name a rendition that does not exist (a `large` of a small photo).
async fn first_rendition(
    client: &UnstirClient,
    image_id: u32,
    keys: &[String],
) -> anyhow::Result<Bytes> {
    for key in keys {
        match client
            .get(format!("{BASE_IMAGES}/images/{image_id}/content/{key}"))
            .bytes()
            .await
        {
            Err(error) if not_found(&error) => continue,
            result => return result,
        }
    }
    anyhow::bail!("photo {image_id} has none of {keys:?}")
}

/// One line of `provenance.jsonl`, one per photo.
#[derive(Serialize)]
struct Record<'a> {
    image_id: u32,
    /// Place among the photos of `object`; 0 is its primary photo.
    rank: usize,
    object: &'a ErfgoedObject,
    typologie: &'a [String],
}

fn typologies(detail: Detail) -> Vec<String> {
    detail
        .kenmerkgroepen
        .into_iter()
        .flat_map(|g| g.thesaurus)
        .filter(|t| t.kenmerk.naam == "typologie")
        .map(|t| t.uri)
        .collect()
}

fn buildings<'a>(
    client: &'a UnstirClient,
    base: &'a Url,
) -> impl Stream<Item = anyhow::Result<ErfgoedObject>> + 'a {
    stream::try_unfold(Some(0usize), move |start| async move {
        let Some(start) = start else {
            return anyhow::Ok(None);
        };
        let page = client
            .get(base.join("erfgoedobjecten")?)
            .query(&[("typologie", format!("{TYPES}{ROOT}"))])
            .query(&FILTERS)
            .header("Range", format!("items={}-{}", start, start + PAGE - 1))
            .json::<Vec<ErfgoedObject>>()
            .await?;

        if page.is_empty() {
            return Ok(None);
        }

        let next = (page.len() == PAGE).then_some(start + PAGE);
        Ok(Some((stream::iter(page.into_iter().map(anyhow::Ok)), next)))
    })
    .try_flatten()
}

/// What happened to one object.
enum Outcome {
    /// No photos.
    NoPhoto,
    /// Photos on disk and in `provenance.jsonl` already.
    Known,
    New {
        object: ErfgoedObject,
        typologie: Vec<String>,
        images: Vec<u32>,
    },
    Failed { object: u32, error: String },
}

/// One line of `failures.jsonl`.
#[derive(Serialize)]
struct Failure<'a> {
    object: u32,
    error: &'a str,
}

struct Paths {
    images: PathBuf,
    dithered: PathBuf,
}

/// The image ids of each object in `provenance.jsonl`. Lines without a `rank`
/// are from before the crawler listed all photos, so their objects are left
/// out and listed again. A last line without its newline (a run that stopped
/// while writing it) is left out, and gets its newline, so the next line starts
/// on its own.
fn known_objects(path: &Path) -> anyhow::Result<HashMap<u32, Vec<u32>>> {
    #[derive(Deserialize)]
    struct Seen {
        image_id: u32,
        rank: Option<usize>,
        object: SeenObject,
    }
    #[derive(Deserialize)]
    struct SeenObject {
        id: u32,
    }

    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)?;
    let known = BufReader::new(&file)
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| serde_json::from_str::<Seen>(&line).ok())
        .filter(|seen| seen.rank.is_some())
        .fold(HashMap::<u32, Vec<u32>>::new(), |mut known, seen| {
            known.entry(seen.object.id).or_default().push(seen.image_id);
            known
        });

    if file.metadata()?.len() > 0 {
        let mut last = [0u8];
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            file.write_all(b"\n")?;
        }
    }
    Ok(known)
}

fn append(path: &Path) -> anyhow::Result<File> {
    Ok(OpenOptions::new().append(true).create(true).open(path)?)
}

/// The photo of `image_id`, as `<id>.jpg` and its dithered `styled/<id>.png`,
/// in the first of `keys` that exists. Without keys, they come from its image
/// bank record. The jpg is written last, through a temporary file, so a jpg on
/// disk is whole.
async fn download(
    client: &UnstirClient,
    image_id: u32,
    keys: &[String],
    paths: &Paths,
) -> anyhow::Result<()> {
    let looked_up;
    let keys = if keys.is_empty() {
        looked_up = client
            .get(format!("{BASE_IMAGES}/images/{image_id}"))
            .json::<Photo>()
            .await?
            .storage
            .ranked();
        &looked_up
    } else {
        keys
    };
    let bytes = first_rendition(client, image_id, keys).await?;
    let dithered = paths.dithered.join(format!("{image_id}.png"));
    let bytes = tokio::task::spawn_blocking(move || -> anyhow::Result<Bytes> {
        print_image_bytes(&bytes)?.save(dithered)?;
        Ok(bytes)
    })
    .await??;
    let image = paths.images.join(format!("{image_id}.jpg"));
    let partial = paths.images.join(format!("{image_id}.jpg.part"));
    tokio::fs::write(&partial, &bytes).await?;
    tokio::fs::rename(&partial, &image).await?;
    Ok(())
}

/// Up to `max` photos of `object`, its primary photo first, with the rendition
/// to download. A photo with the same image hash as an earlier one is the same
/// photo uploaded again, and is left out, as is a listed photo that is not
/// public or has no JPEG.
/// A primary photo that is not on the first page has no rendition yet.
async fn photos(
    client: &UnstirClient,
    object: &ErfgoedObject,
    max: usize,
) -> anyhow::Result<Vec<(u32, Vec<String>)>> {
    let primary = object
        .primaire_foto
        .as_deref()
        .and_then(|f| f.rsplit('/').next()?.parse::<u32>().ok());
    let listed = client
        .get(format!("{BASE_IMAGES}/images"))
        .query(&[("erfgoedobject", object.uri.as_str())])
        .header("Range", format!("items=0-{}", max - 1))
        .json::<Vec<Photo>>()
        .await?;

    let (first, rest): (Vec<_>, Vec<_>) = listed.into_iter().partition(|p| Some(p.id) == primary);
    let listed = |photo: Photo| {
        Some(photo)
            .filter(|p| p.visibility == "publiek")
            .map(Photo::parts)
            .filter(|(_, _, keys)| !keys.is_empty())
    };
    let head = match (first.into_iter().next(), primary) {
        (Some(photo), _) => listed(photo),
        (None, Some(id)) => Some((id, None, Vec::new())),
        (None, None) => None,
    };

    let (mut ids, mut hashes) = (HashSet::new(), HashSet::new());
    Ok(head
        .into_iter()
        .chain(rest.into_iter().filter_map(listed))
        .filter_map(|(id, hash, keys)| {
            (ids.insert(id) && hash.is_none_or(|h| hashes.insert(h))).then_some((id, keys))
        })
        .take(max)
        .collect())
}

/// Download the photos that are not on disk, trying their renditions in order.
async fn missing<'a>(
    client: &UnstirClient,
    photos: impl Iterator<Item = (u32, &'a [String])>,
    paths: &Paths,
) -> anyhow::Result<()> {
    stream::iter(photos.map(anyhow::Ok))
        .try_for_each(|(id, keys)| async move {
            if !tokio::fs::try_exists(paths.images.join(format!("{id}.jpg"))).await? {
                download(client, id, keys, paths).await?;
            }
            Ok(())
        })
        .await
}

/// Download what is missing of `object`: its photos when they are not on disk,
/// its photo list and typologies when it is not in `provenance.jsonl`.
async fn fetch(
    client: &UnstirClient,
    base: &Url,
    paths: &Paths,
    known: &HashMap<u32, Vec<u32>>,
    max: usize,
    object: ErfgoedObject,
) -> anyhow::Result<Outcome> {
    if let Some(images) = known.get(&object.id) {
        missing(client, images.iter().map(|&id| (id, &[][..])), paths).await?;
        return Ok(Outcome::Known);
    }

    let found = photos(client, &object, max).await?;
    if found.is_empty() {
        return Ok(Outcome::NoPhoto);
    }
    missing(
        client,
        found.iter().map(|(id, keys)| (*id, keys.as_slice())),
        paths,
    )
    .await?;
    let images = found.into_iter().map(|(id, _)| id).collect();

    let detail = client
        .get(base.join(&format!("erfgoedobjecten/{}", object.id))?)
        .json::<Detail>()
        .await?;
    Ok(Outcome::New {
        object,
        typologie: typologies(detail),
        images,
    })
}

#[derive(Default, Debug)]
struct Counts {
    new: usize,
    photos: usize,
    known: usize,
    no_photo: usize,
    failed: usize,
}

struct Output {
    provenance: File,
    failures: File,
    counts: Counts,
}

fn line<T: Serialize>(value: &T) -> anyhow::Result<Vec<u8>> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    Ok(line)
}

impl Output {
    fn write(&mut self, outcome: Outcome) -> anyhow::Result<()> {
        match outcome {
            Outcome::NoPhoto => self.counts.no_photo += 1,
            Outcome::Known => self.counts.known += 1,
            Outcome::New {
                object,
                typologie,
                images,
            } => {
                let lines = images
                    .iter()
                    .enumerate()
                    .map(|(rank, &image_id)| {
                        line(&Record {
                            image_id,
                            rank,
                            object: &object,
                            typologie: &typologie,
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .concat();
                self.provenance.write_all(&lines)?;
                self.counts.new += 1;
                self.counts.photos += images.len();
            }
            Outcome::Failed { object, error } => {
                eprintln!("FAILED object {object}: {error}");
                let failure = Failure {
                    object,
                    error: &error,
                };
                self.failures.write_all(&line(&failure)?)?;
                self.counts.failed += 1;
            }
        }
        Ok(())
    }
}

/// Download up to `max_photos` photos (primary first, at most [`MAX_PHOTOS`])
/// and the provenance of every building, into `./imgs`.
///
/// A run continues where an earlier one stopped: photos on disk are not
/// downloaded again, and objects in `provenance.jsonl` are not asked for again,
/// so a larger `max_photos` only applies to objects that are not there yet.
/// An object that fails (after retries) is logged in `failures.jsonl`, and the
/// run goes on. Only a page of the object list that keeps failing stops it.
pub async fn get_buildings(client: &UnstirClient, max_photos: usize) -> anyhow::Result<()> {
    let max = max_photos.clamp(1, MAX_PHOTOS);
    let images = PathBuf::from("./imgs");
    let paths = Paths {
        dithered: images.join("styled"),
        images,
    };
    tokio::fs::create_dir_all(&paths.dithered).await?;
    let provenance_path = paths.images.join("provenance.jsonl");
    let known = known_objects(&provenance_path)?;
    eprintln!(
        "{} objects already in {}",
        known.len(),
        provenance_path.display()
    );
    let output = Output {
        provenance: append(&provenance_path)?,
        failures: append(&paths.images.join("failures.jsonl"))?,
        counts: Counts::default(),
    };

    let base = Url::parse(BASE_INVENTORY)?;
    let (paths, known, base) = (&paths, &known, &base);

    let output = buildings(client, base)
        .map_ok(|object| async move {
            let id = object.id;
            anyhow::Ok(
                fetch(client, base, paths, known, max, object)
                    .await
                    .unwrap_or_else(|error| Outcome::Failed {
                        object: id,
                        error: format!("{error:#}"),
                    }),
            )
        })
        .try_buffer_unordered(8)
        .try_fold(output, |mut output, outcome| async move {
            tokio::task::spawn_blocking(move || {
                output.write(outcome)?;
                anyhow::Ok(output)
            })
            .await?
        })
        .await?;

    eprintln!("done: {:?}", output.counts);
    Ok(())
}
