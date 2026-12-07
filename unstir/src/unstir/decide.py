"""One decision per plate, from the candidates and scores in a match store.

A plate shows at most one building, so its candidates are compared with each
other: the best reference (most `f_inliers`) is a match when

- it has at least `min_f` fundamental matrix inliers,
- at least `min_ratio` of its matches are inliers, and
- it has at least `margin` more inliers than the next best reference.

The margin rejects look-alike churches: when two references score about the
same, neither is trusted. On the labels of rounds 1 and 2 this gave precision
0.92 and recall 0.95 with the defaults (chosen on those same labels).

A photo can also show several objects (a row of guild houses), and then the
margin is wrong: neighbours are not look-alikes. A reference photo is about the
object in its centre, and often shows its neighbours at the sides. So the part
of the photo a candidate claims is its `subject` area: the grid cells that hold
the inliers in the centre of its own photo. `groups` only lets candidates
compete when their subject areas overlap, and `decide_parts` gives one verdict
per group, with the margin inside it. A candidate that only matches at the side
of its photo (a neighbour) cannot win against one that matches in the centre.
Weak candidates take part too, but only passing ones can win, so when all
areas overlap the result is the one of `decide`.

Writes `decisions.csv` (every plate) and `matches.jsonl` (the matches, in the
pairs format, so `unstir serve` can show them for a check) into the store.
"""

import csv
import io
import json
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from common.fs import atomic_write

if TYPE_CHECKING:
    from .store import MatchStore

logger = logging.getLogger(__name__)

PROVENANCE = "provenance.jsonl"


@dataclass(frozen=True)
class Rule:
    min_f: int = 150
    min_ratio: float = 0.8
    margin: int = 50
    overlap: float = 0.5
    """Share of the smaller area that two candidates must share to compete."""
    middle: float = 0.4
    """The middle part of the reference photo width that counts as its centre."""
    min_centred: float = 0.2
    """Least share of the inliers in that centre: below it, the candidate only
    matches a neighbour at the side of its photo."""
    area_grid: int = 16
    """Areas are cells of an area_grid x area_grid grid over the photo. At 8,
    two narrow houses in a wide photo of a row share too many cells."""


def ratio(row: dict) -> float:
    return row["f_inliers"] / max(row["matches"], 1)


def passing(row: dict, rule: Rule) -> bool:
    return row["f_inliers"] >= rule.min_f and ratio(row) >= rule.min_ratio


def shared(a: frozenset[int], b: frozenset[int]) -> float:
    """The share of the smaller area that is also in the other one."""
    smaller = min(len(a), len(b))
    return len(a & b) / smaller if smaller else 0.0


def subject(row: dict, rule: Rule) -> bool:
    """The candidate matches the object its reference photo is about, not only
    a neighbour at the side of that photo."""
    return row["centred"] >= rule.min_centred


def groups(candidates: list[dict], rule: Rule) -> list[list[dict]]:
    """Candidates that claim the same part of the photo, strongest first.

    Candidates need an `area` (grid cells in the photo that hold their inliers),
    a `subject` area (the same for the inliers in the centre of their own photo)
    and `centred`.

    Each group is the strongest subject candidate left and every other one
    left whose `subject` area overlaps it. Overlaps do not chain, so a row of
    houses with shared walls does not become one group. A candidate that only
    matches at the side of its photo joins the group whose full `area` it
    overlaps most, or gets a group of its own. Without any subject candidate,
    all candidates are one group, as in `decide`.
    """
    ordered = sorted(candidates, key=lambda r: -r["f_inliers"])
    left = [r for r in ordered if subject(r, rule)]
    if not left:
        return [ordered] if ordered else []
    found = []
    while left:
        seed, *rest = left
        group = [seed] + [
            r for r in rest if shared(seed["subject"], r["subject"]) >= rule.overlap
        ]
        found.append(group)
        taken = {id(r) for r in group}
        left = [r for r in rest if id(r) not in taken]
    for edge in (r for r in ordered if not subject(r, rule)):
        overlaps = [shared(g[0]["area"], edge["area"]) for g in found]
        best = max(range(len(found)), key=overlaps.__getitem__)
        if overlaps[best] >= rule.overlap:
            found[best].append(edge)
        else:
            found.append([edge])
    return found


def decide_group(group: list[dict], rule: Rule, *, edges_compete: bool) -> dict:
    """One verdict for candidates on the same part of the photo. `how` says
    which step decided: `alone`, `margin`, or `edge` (only candidates that
    match at the side of their photo). With `edges_compete`, every candidate
    competes on margin, as in `decide`."""
    contenders = sorted(
        group if edges_compete else [r for r in group if subject(r, rule)],
        key=lambda r: -r["f_inliers"],
    )
    best = contenders[0] if contenders else group[0]
    second = contenders[1] if len(contenders) > 1 else None
    how = "edge" if not contenders else "margin" if second else "alone"
    margin = best["f_inliers"] - (second["f_inliers"] if second else 0)
    match = (
        how != "edge"
        and passing(best, rule)
        and (second is None or margin >= rule.margin)
    )
    return {
        "plate": best["plate"],
        "decision": "match" if match else "no_match",
        "reference": best["reference"],
        "f_inliers": best["f_inliers"],
        "ratio": round(ratio(best), 3),
        "h_inliers": best["h_inliers"],
        "margin": margin,
        "rank": best["rank"],
        "second": second["reference"] if second else "",
        "second_f_inliers": second["f_inliers"] if second else 0,
        "group": len(group),
        "centred": best["centred"],
        "how": how,
    }


def decide_parts(candidates: list[dict], rule: Rule) -> list[tuple[list[dict], dict]]:
    """Each group of `groups` with its verdict, strongest group first."""
    edges_compete = not any(subject(r, rule) for r in candidates)
    return [
        (group, decide_group(group, rule, edges_compete=edges_compete))
        for group in groups(candidates, rule)
    ]


def provenance(references: Path | None) -> dict[str, dict]:
    """What the scraper recorded per reference photo, by file name, if it is there."""
    path = references / PROVENANCE if references is not None else None
    if path is None or not path.is_file():
        return {}
    found = {}
    with path.open(encoding="utf-8") as file:
        for line in filter(str.strip, file):
            row = json.loads(line)
            thing = row.get("object", {})
            found[f"{row['image_id']}.jpg"] = {
                "name": thing.get("naam", ""),
                "location": thing.get("locatie_samenvatting", ""),
                "uri": thing.get("uri", ""),
            }
    return found


def decide(rows: list[dict], rule: Rule) -> list[dict]:
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_plate[row["plate"]].append(row)

    def one(candidates: list[dict]) -> dict:
        best, *rest = sorted(candidates, key=lambda r: -r["f_inliers"])
        second = rest[0] if rest else None
        margin = best["f_inliers"] - (second["f_inliers"] if second else 0)
        match = (
            best["f_inliers"] >= rule.min_f
            and ratio(best) >= rule.min_ratio
            and margin >= rule.margin
        )
        return {
            "plate": best["plate"],
            "decision": "match" if match else "no_match",
            "reference": best["reference"],
            "f_inliers": best["f_inliers"],
            "ratio": round(ratio(best), 3),
            "h_inliers": best["h_inliers"],
            "margin": margin,
            "rank": best["rank"],
            "second": second["reference"] if second else "",
            "second_f_inliers": second["f_inliers"] if second else 0,
        }

    return sorted(
        (one(c) for c in by_plate.values()),
        key=lambda d: (d["decision"] != "match", -d["f_inliers"]),
    )


def run(
    store: "MatchStore", rule: Rule, plate_images: Path, reference_images: Path
) -> None:
    decisions = decide(store.rows(plate_images, reference_images), rule)
    known = provenance(reference_images)
    for d in decisions:
        d.update(known.get(Path(d["reference"]).name, {}))

    output = store.path
    columns = list(dict.fromkeys(key for d in decisions for key in d))
    text = io.StringIO()
    writer = csv.DictWriter(text, columns)
    writer.writeheader()
    writer.writerows(decisions)
    atomic_write(output / "decisions.csv", text.getvalue())

    matches = [d for d in decisions if d["decision"] == "match"]
    atomic_write(
        output / "matches.jsonl", "".join(json.dumps(d) + "\n" for d in matches)
    )
    store.update_meta(rule=asdict(rule), matched_plates=len(matches))
    logger.info(
        f"{len(matches):,} of {len(decisions):,} plates match a reference. "
        f"Written to {output}/decisions.csv and matches.jsonl"
    )
