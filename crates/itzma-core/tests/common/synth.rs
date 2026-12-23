//! Seeded synthetic records for tests: the same seed gives the same records
//! on every run and platform, so a failure replays.

use itzma_core::Document;
use serde_json::json;

use super::Lcg;

/// `n` records `<prefix>-0000..`, each with a `dim`-wide vector, a numeric
/// attribute `k` in `0..buckets` and a text attribute `g` of three values.
pub fn records(seed: u64, prefix: &str, n: usize, dim: usize, buckets: u64) -> Vec<Document> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: rng.vector(dim),
            attrs: Some(json!({ "k": rng.below(buckets), "g": format!("g-{}", i % 3) })),
            sparse: Some(vec![((i % 5) as u32, 1.0 + (i % 4) as f32)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}
