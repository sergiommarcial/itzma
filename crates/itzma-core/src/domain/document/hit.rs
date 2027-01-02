//! One search result: the words every candidate source answers in.

/// One search result.
///
/// Results come back sorted by ascending `distance`, so the first hit is the
/// closest.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Id of the matching [`Document`](super::Document).
    pub id: String,
    /// Distance from the query under the namespace's metric. Lower is closer
    /// for every metric, and the value can be negative (see
    /// [`Metric::Dot`](super::Metric::Dot)). Compare distances within one query only; the scale
    /// differs between metrics.
    pub distance: f32,
    /// The document's attributes, exactly as stored.
    pub attrs: Option<serde_json::Value>,
}
