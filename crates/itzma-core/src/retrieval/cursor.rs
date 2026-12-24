//! The opaque cursor a paged search hands back.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::request::{SearchRequest, SearchResponse, Snapshot, TraceLevel};
use crate::error::{ItzmaError, Result};

/// The deepest position a cursor can name. A caller walking everything uses
/// `scan`, which is the right tool for exports.
pub const MAX_CURSOR_POSITIONS: usize = 10_000;

/// The longest cursor a request carries, in bytes. A real cursor is a few
/// hundred; the cap is checked before anything is decoded.
pub(crate) const MAX_CURSOR_BYTES: usize = 1_024;

/// Where the next page of a search starts.
///
/// Opaque: pass back exactly what a response's `next` held, with the same
/// request. It names the state of the namespace the first page read, and the
/// request it came from, so a different request is refused. itzma keeps no
/// history, so the cursor works only while that state is still current: any
/// write, compaction or index build ends it with
/// [`CursorExpired`](crate::ItzmaError::CursorExpired).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Cursor(String);

impl Cursor {
    /// A cursor holding `encoded`. For a cursor a response returned and a
    /// caller kept as text.
    #[must_use]
    pub fn new(encoded: impl Into<String>) -> Self {
        Self(encoded.into())
    }

    /// The cursor as text, to store or send.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a cursor holds, before the checksum.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Body {
    /// Format of this body.
    v: u8,
    /// Snapshot generation.
    g: u64,
    /// Snapshot seq.
    s: u64,
    /// SHA-256 of the request without its cursor, in hex.
    d: String,
    /// Hits already returned, pins included.
    p: usize,
    /// Score bits of the last hit returned.
    b: Option<u32>,
    /// Id of the last hit returned.
    i: String,
    /// The state of the edges namespace a graph source walked, as
    /// (generation, seq), so a later page walks the same edges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    e: Option<(u64, u64)>,
}

/// A walk's place, decoded and checked against the request.
#[derive(Debug)]
pub(crate) struct Resume {
    positions: usize,
    last: (Option<u32>, String),
    digest: String,
    snapshot: Snapshot,
}

/// Bytes of the checksum: tamper evidence, not a MAC.
const CHECK_BYTES: usize = 8;

/// The digest of what a request asks, without how much trace it keeps: every
/// field that changes the answer, `top_k` too, so a walk cannot change its
/// page size.
pub(crate) fn request_digest(request: &SearchRequest) -> Result<String> {
    let mut plain = request.clone();
    plain.cursor = None;
    plain.trace = TraceLevel::Off;
    let mut bytes = serde_json::to_vec(&plain)
        .map_err(|_| ItzmaError::InvalidQuery("the request cannot be digested"))?;
    // The namespaces of a graph source are handles, not JSON: a cursor made
    // over one edge namespace must not page over another at the same state.
    for source in &plain.sources {
        if let super::SourceSpec::Graph(graph) = source {
            for handle in [graph.edges.namespace.as_ref(), graph.entities.as_ref()] {
                bytes.push(0);
                if let Some(handle) = handle {
                    bytes.extend_from_slice(handle.0.id().as_bytes());
                }
            }
        }
    }
    // The model is not in the JSON; a walk must not change it.
    if let Some(model) = plain.rerank.as_ref().and_then(|spec| spec.handle()) {
        bytes.extend_from_slice(model.name().as_bytes());
    }
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    out
}

fn checksum(body: &[u8]) -> [u8; CHECK_BYTES] {
    let full = Sha256::digest(body);
    let mut out = [0u8; CHECK_BYTES];
    out.copy_from_slice(&full[..CHECK_BYTES]);
    out
}

fn encode(body: &Body) -> Cursor {
    let mut bytes = serde_json::to_vec(body).unwrap_or_default();
    let check = checksum(&bytes);
    bytes.extend_from_slice(&check);
    Cursor(base64_url(&bytes))
}

fn decode(cursor: &Cursor) -> Result<Body> {
    let invalid = || ItzmaError::InvalidQuery("the cursor is not one this library returned");
    let bytes = unbase64_url(cursor.as_str()).ok_or_else(invalid)?;
    let split = bytes.len().checked_sub(CHECK_BYTES).ok_or_else(invalid)?;
    let (body, check) = bytes.split_at(split);
    if checksum(body) != check {
        return Err(invalid());
    }
    let body: Body = serde_json::from_slice(body).map_err(|_| invalid())?;
    if body.v != 1 {
        return Err(ItzmaError::InvalidQuery("the cursor's version is unknown"));
    }
    Ok(body)
}

/// Check the request's cursor, if it has one, and make the request that
/// computes the pages so far: the same request, `positions + top_k` deep. The
/// page is what follows `positions`. [`close`] checks the namespace is still at
/// the state the cursor named.
pub(crate) fn open(request: &SearchRequest) -> Result<Option<(Resume, SearchRequest)>> {
    let Some(cursor) = &request.cursor else {
        return Ok(None);
    };
    let body = decode(cursor)?;
    if body.d != request_digest(request)? {
        return Err(ItzmaError::InvalidQuery(
            "the cursor was made for a different request",
        ));
    }
    let depth = body
        .p
        .checked_add(request.top_k)
        .filter(|depth| *depth <= MAX_CURSOR_POSITIONS)
        .ok_or(ItzmaError::InvalidQuery(
            "the cursor is past the deepest position a search pages to; scan exports",
        ))?;
    let mut inner = request.clone();
    inner.cursor = None;
    inner.top_k = depth;
    inner.skip = body.p;
    if let Some((generation, seq)) = body.e {
        for source in &mut inner.sources {
            if let super::SourceSpec::Graph(graph) = source {
                graph.edges_at = Some(Snapshot { generation, seq });
            }
        }
    }
    let resume = Resume {
        positions: body.p,
        last: (body.b, body.i),
        digest: body.d,
        snapshot: Snapshot {
            generation: body.g,
            seq: body.s,
        },
    };
    Ok(Some((resume, inner)))
}

/// Cut the page out of `response`, which holds every hit up to the page's
/// end, and offer the next cursor when the page is full.
///
/// A response read at another state than the cursor's is
/// [`CursorExpired`](ItzmaError::CursorExpired): there is no history to read
/// the old state back from.
pub(crate) fn close(
    request: &SearchRequest,
    resume: Option<Resume>,
    response: &mut SearchResponse,
) -> Result<()> {
    let mut digest = resume.as_ref().map(|r| r.digest.clone());
    let mut positions = 0;
    if let Some(resume) = resume {
        if response.snapshot != resume.snapshot {
            return Err(ItzmaError::CursorExpired {
                generation: resume.snapshot.generation,
            });
        }
        positions = resume.positions;
        let last = response
            .hits
            .get(positions.wrapping_sub(1))
            .map(|hit| (hit.score.map(f32::to_bits), hit.id.clone()));
        if last.as_ref() != Some(&resume.last) {
            // Only a fused list whose default depth moved with the page gets
            // here: the same state gave a different answer.
            return Err(ItzmaError::InvalidQuery(
                "the cursor no longer matches the answer; start again from the first page",
            ));
        }
        response.hits.drain(..positions);
    }
    if request.top_k == 0 || response.hits.len() < request.top_k {
        return Ok(());
    }
    let digest = match digest.take() {
        Some(digest) => digest,
        None => request_digest(request)?,
    };
    let Some(end) = response.hits.last() else {
        return Ok(());
    };
    response.next = Some(encode(&Body {
        v: 1,
        g: response.snapshot.generation,
        s: response.snapshot.seq,
        d: digest,
        p: positions + request.top_k,
        b: end.score.map(f32::to_bits),
        i: end.id.clone(),
        e: response.graph_snapshot.map(|s| (s.generation, s.seq)),
    }));
    Ok(())
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// URL-safe base64 without padding.
fn base64_url(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (at, b)| n | u32::from(*b) << (16 - 8 * at));
        for at in 0..=chunk.len() {
            out.push(char::from(ALPHABET[(n >> (18 - 6 * at) & 63) as usize]));
        }
    }
    out
}

/// The bytes of `text`, or `None` for anything `base64_url` could not have
/// written (a stray character, a length no encoding gives, set padding bits).
fn unbase64_url(text: &str) -> Option<Vec<u8>> {
    let sextet = |c: u8| ALPHABET.iter().position(|a| *a == c).map(|p| p as u32);
    let raw = text.as_bytes();
    if raw.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 4 * 3 + 2);
    for chunk in raw.chunks(4) {
        let mut n = 0u32;
        for (at, c) in chunk.iter().enumerate() {
            n |= sextet(*c)? << (18 - 6 * at);
        }
        let bytes = chunk.len() * 6 / 8;
        let whole = n.to_be_bytes();
        out.extend_from_slice(&whole[1..=bytes]);
        if n & ((1 << (24 - 8 * bytes)) - 1) != 0 {
            return None;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::request::SearchHit;

    fn request() -> SearchRequest {
        SearchRequest::dense(vec![0.5, 1.5], 10)
    }

    fn cursor_at(positions: usize, request: &SearchRequest) -> Cursor {
        encode(&Body {
            v: 1,
            g: 4,
            s: 9,
            d: request_digest(request).unwrap(),
            p: positions,
            b: Some(1.5f32.to_bits()),
            i: "d-1".into(),
            e: None,
        })
    }

    fn hit(id: &str, score: f32) -> SearchHit {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "score": score,
            "sources": [],
            "attrs": null,
        }))
        .unwrap()
    }

    fn response(snapshot: Snapshot, hits: Vec<SearchHit>) -> SearchResponse {
        let mut response: SearchResponse = serde_json::from_value(serde_json::json!({
            "hits": [],
            "snapshot": { "generation": snapshot.generation, "seq": snapshot.seq },
        }))
        .unwrap();
        response.hits = hits;
        response
    }

    #[test]
    fn base64_round_trips_every_length_and_refuses_what_it_did_not_write() {
        for n in 0..40u8 {
            let bytes: Vec<u8> = (0..n).map(|i| i.wrapping_mul(37).wrapping_add(n)).collect();
            let text = base64_url(&bytes);
            assert!(text.bytes().all(|b| ALPHABET.contains(&b)));
            assert_eq!(unbase64_url(&text), Some(bytes), "{n}");
        }
        for bad in ["A", "AAAAA", "AB=", "A+/A", "AAA\n", "Zh", "ZhZ"] {
            assert_eq!(unbase64_url(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_cursor_round_trips_and_names_its_place() {
        let request = request();
        let cursor = cursor_at(30, &request);
        let body = decode(&cursor).unwrap();
        assert_eq!((body.g, body.s, body.p), (4, 9, 30));
        let (resume, inner) = open(&request.clone().cursor(Some(cursor)))
            .unwrap()
            .unwrap();
        assert_eq!(resume.positions, 30);
        assert_eq!(
            resume.snapshot,
            Snapshot {
                generation: 4,
                seq: 9
            }
        );
        assert_eq!(inner.top_k, 40);
        assert_eq!(inner.skip, 30);
        assert!(inner.cursor.is_none());
    }

    #[test]
    fn a_request_without_a_cursor_opens_to_nothing() {
        assert!(open(&request()).unwrap().is_none());
    }

    #[test]
    fn a_cursor_past_the_deepest_position_is_refused_by_name() {
        let request = request();
        let ok = cursor_at(MAX_CURSOR_POSITIONS - 10, &request);
        assert!(open(&request.clone().cursor(Some(ok))).is_ok());
        let past = cursor_at(MAX_CURSOR_POSITIONS - 9, &request);
        let err = open(&request.clone().cursor(Some(past))).unwrap_err();
        assert!(err.to_string().contains("deepest position"), "{err}");
    }

    #[test]
    fn a_cursor_made_for_another_request_is_refused() {
        let cursor = cursor_at(10, &request());
        let other = SearchRequest::dense(vec![0.5, 1.5], 11).cursor(Some(cursor));
        let err = open(&other).unwrap_err();
        assert!(err.to_string().contains("different request"), "{err}");
    }

    #[test]
    fn the_digest_ignores_how_much_the_request_traces_and_covers_top_k() {
        let base = request();
        let same = base.clone().trace(TraceLevel::Counts);
        assert_eq!(
            request_digest(&base).unwrap(),
            request_digest(&same).unwrap()
        );
        let other = SearchRequest::dense(vec![0.5, 1.5], 11);
        assert_ne!(
            request_digest(&base).unwrap(),
            request_digest(&other).unwrap()
        );
    }

    #[test]
    fn a_flipped_byte_anywhere_fails_the_checksum() {
        let text = cursor_at(10, &request()).as_str().to_owned();
        for at in 0..text.len() {
            let mut bytes = text.clone().into_bytes();
            bytes[at] = if bytes[at] == b'A' { b'B' } else { b'A' };
            let flipped = Cursor::new(String::from_utf8(bytes).unwrap());
            assert!(decode(&flipped).is_err(), "byte {at}");
        }
    }

    #[test]
    fn a_full_first_page_offers_a_cursor_and_a_short_one_does_not() {
        let request = SearchRequest::dense(vec![0.5, 1.5], 2);
        let snapshot = Snapshot {
            generation: 4,
            seq: 9,
        };
        let mut full = response(snapshot, vec![hit("a", -1.0), hit("b", -2.0)]);
        close(&request, None, &mut full).unwrap();
        let body = decode(full.next.as_ref().unwrap()).unwrap();
        assert_eq!((body.g, body.s, body.p, body.i.as_str()), (4, 9, 2, "b"));
        let mut short = response(snapshot, vec![hit("a", -1.0)]);
        close(&request, None, &mut short).unwrap();
        assert!(short.next.is_none());
    }

    #[test]
    fn a_second_page_drops_what_the_first_returned_and_walks_on() {
        let first = SearchRequest::dense(vec![0.5, 1.5], 2);
        let snapshot = Snapshot {
            generation: 4,
            seq: 9,
        };
        let mut page_one = response(snapshot, vec![hit("a", -1.0), hit("b", -2.0)]);
        close(&first, None, &mut page_one).unwrap();
        let second = first.clone().cursor(page_one.next.clone());
        let (resume, inner) = open(&second).unwrap().unwrap();
        assert_eq!((inner.top_k, inner.skip), (4, 2));
        let mut page_two = response(
            snapshot,
            vec![
                hit("a", -1.0),
                hit("b", -2.0),
                hit("c", -3.0),
                hit("d", -4.0),
            ],
        );
        close(&second, Some(resume), &mut page_two).unwrap();
        let ids: Vec<_> = page_two.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, ["c", "d"]);
        let body = decode(page_two.next.as_ref().unwrap()).unwrap();
        assert_eq!((body.p, body.i.as_str()), (4, "d"));
    }

    #[test]
    fn a_write_or_a_new_manifest_expires_the_cursor() {
        let first = SearchRequest::dense(vec![0.5, 1.5], 2);
        let before = Snapshot {
            generation: 4,
            seq: 9,
        };
        let mut page_one = response(before, vec![hit("a", -1.0), hit("b", -2.0)]);
        close(&first, None, &mut page_one).unwrap();
        let second = first.cursor(page_one.next.clone());
        for after in [
            Snapshot {
                generation: 4,
                seq: 10,
            },
            Snapshot {
                generation: 5,
                seq: 9,
            },
        ] {
            let (resume, _) = open(&second).unwrap().unwrap();
            let mut page = response(after, vec![hit("a", -1.0), hit("b", -2.0), hit("c", -3.0)]);
            let err = close(&second, Some(resume), &mut page).unwrap_err();
            assert!(
                matches!(err, ItzmaError::CursorExpired { generation: 4 }),
                "{err}"
            );
        }
    }

    #[test]
    fn a_changed_last_hit_is_refused_not_paged_over() {
        let first = SearchRequest::dense(vec![0.5, 1.5], 2);
        let snapshot = Snapshot {
            generation: 4,
            seq: 9,
        };
        let mut page_one = response(snapshot, vec![hit("a", -1.0), hit("b", -2.0)]);
        close(&first, None, &mut page_one).unwrap();
        let second = first.cursor(page_one.next.clone());
        let (resume, _) = open(&second).unwrap().unwrap();
        let mut page = response(
            snapshot,
            vec![
                hit("a", -1.0),
                hit("x", -2.0),
                hit("c", -3.0),
                hit("d", -4.0),
            ],
        );
        let err = close(&second, Some(resume), &mut page).unwrap_err();
        assert!(err.to_string().contains("no longer matches"), "{err}");
    }

    #[test]
    fn a_cursor_longer_than_the_cap_fails_validation_before_any_read() {
        let schema = crate::document::Schema::new(2, crate::Metric::L2);
        let long = Cursor::new("A".repeat(MAX_CURSOR_BYTES + 1));
        let err = request().cursor(Some(long)).check(&schema).unwrap_err();
        assert!(err.to_string().contains("too long"), "{err}");
    }
}
