use unstirring::{UnstirClient, UnstirClientConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let max_photos = std::env::args()
        .nth(1)
        .map(|arg| arg.parse::<usize>())
        .transpose()?
        .unwrap_or(10);
    let client = UnstirClient::new(UnstirClientConfig::default())?;

    unstirring::inventory::get_buildings(&client, max_photos).await?;

    Ok(())
}
