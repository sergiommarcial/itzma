//! The namespace manifest and its compare-and-swap update.
//!
//! The manifest is the one mutable object in a namespace. It records the
//! schema, which segment files are live, and how much of the WAL has been
//! folded into segments. Everything else in a namespace is written once and
//! never modified.
//!
//! It also carries the namespace's WAL and segment format levels, which is how
//! a newer build tells older ones to stay away (see [`Manifest::wal_format`]
//! and [`Manifest::segment_format`]).
//!
//! Two operations change it, and both rely on the object store to arbitrate
//! between concurrent writers:
//!
//! - [`create`] writes it with put-if-absent, so exactly one caller creates a
//!   namespace.
//! - [`update`] and [`update_if`] rewrite it with a conditional put tied to
//!   the version that was read, so concurrent updates cannot silently
//!   overwrite each other. Compaction publishes segments through
//!   [`update_if`].

use crate::document::section::Slot;
use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, UpdateVersion};
use serde::{Deserialize, Serialize};

use crate::document::Schema;
use crate::error::{ItzmaError, Result};
use crate::wal;

/// Version stamped into every manifest. [`load`] rejects any other value with
/// [`ItzmaError::UnsupportedFormat`].
pub const FORMAT_VERSION: u32 = 1;

/// The newest segment version this build reads, and the highest level
/// [`Namespace::upgrade_segment_format`](crate::Namespace::upgrade_segment_format)
/// accepts. [`decode`](crate::segment::decode) rejects a version above it (and 0) with
/// [`ItzmaError::UnsupportedFormat`]. A change to an encoding must add a
/// version, because correctness relies on two builders producing identical
/// bytes.
pub const SEGMENT_FORMAT_VERSION: u32 = 3;

/// The segment level a namespace created by this build starts at, which can
/// trail [`SEGMENT_FORMAT_VERSION`]: a new version is readable first and written by
/// default only once it pays off (version 3 is opt-in until its zone
/// maps are used).
pub const DEFAULT_SEGMENT_FORMAT: u32 = 2;
/// How many read-modify-write rounds [`update`] tries before giving up with
/// [`ItzmaError::ManifestContention`].
pub const MAX_UPDATE_ATTEMPTS: u32 = 32;

/// The contents of `<namespace>/manifest/current.json`.
///
/// # JSON form
///
/// ```json
/// {
///   "format_version": 1,
///   "schema": {"dim": 2, "metric": "l2"},
///   "live_segments": [],
///   "wal_folded_through": 0,
///   "wal_format": 5,
///   "segment_format": 2,
///   "indexes": {},
///   "sparse_indexes": {},
///   "attr_indexes": {}
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Encoding version of this object. See [`FORMAT_VERSION`].
    pub format_version: u32,
    /// The publication counter for search snapshots. Older manifests start at zero.
    #[serde(default)]
    pub generation: u64,
    /// Vector shape and metric, fixed when the namespace was created.
    pub schema: Schema,
    /// Ids of the live segments, oldest first. Each id names the WAL range
    /// the segment covers (see [`segment`](crate::segment)); the ranges are
    /// contiguous, start at 1, and end at `wal_folded_through`. Empty until
    /// the first compaction.
    pub live_segments: Vec<String>,
    /// Highest WAL sequence number already folded into segments. WAL objects
    /// up to and including this seq are ignored on read, and the next append
    /// starts at `wal_folded_through + 1`. Zero means nothing has been folded.
    pub wal_folded_through: u64,
    /// The highest WAL object format this namespace may contain. A build
    /// whose own [`wal::FORMAT_VERSION`] is lower refuses the namespace in
    /// [`load`] with [`ItzmaError::WalFormatTooNew`], before it reads any WAL
    /// object it could not decode.
    ///
    /// Only a newer build raises this, once every build that touches the
    /// namespace can read the new format, with
    /// [`Namespace::upgrade_wal_format`](crate::Namespace::upgrade_wal_format).
    /// A keyed write needs level 3.
    pub wal_format: u32,
    /// The newest segment format compaction may write into this namespace, and
    /// the highest one it may contain. A build whose own
    /// [`SEGMENT_FORMAT_VERSION`] is lower refuses the namespace in [`load`]
    /// with [`ItzmaError::SegmentFormatTooNew`]. A manifest without the field
    /// is read as 1.
    ///
    /// A build that reads version 3 also reads version 2, so the level only
    /// decides what a fold or merge writes: at 2 it writes version 2, at 3
    /// version 3. It is raised, once every build that touches the namespace
    /// reads the new version, with
    /// [`Namespace::upgrade_segment_format`](crate::Namespace::upgrade_segment_format).
    pub segment_format: u32,
    /// The index built for each live segment that has one, by segment id.
    /// A segment that is not listed is read whole, as before. A
    /// manifest without the field has none. Derived data: compaction drops an
    /// entry when it retires the segment, and nothing else depends on it.
    #[serde(default)]
    pub indexes: BTreeMap<String, IndexEntry>,
    /// The sparse inverted index built for each live segment that has one,
    /// by segment id. A segment not listed here has no sparse
    /// index — it may still have `sparse.bin` and be searched flat by
    /// `Namespace::query_sparse`. A manifest without the field has none.
    #[serde(default)]
    pub sparse_indexes: BTreeMap<String, SparseIndexEntry>,
    /// The attribute index built for each live segment that has one, by
    /// segment id. A segment not listed here has no attribute index and is
    /// scanned without pruning. A manifest without the field has none.
    #[serde(default)]
    pub attr_indexes: BTreeMap<String, AttrIndexEntry>,
    /// The live segments that have a `payload.bin`. A segment not listed has
    /// none and a read does not ask for one; a listed segment whose
    /// `payload.bin` is gone was collected under the reader, so the read is
    /// retried on a fresh manifest, never answered without its payloads. A
    /// manifest without the field lists none, which is right: payloads need
    /// WAL level 13, and a manifest that old has no segment with any. Compaction
    /// adds an entry when it writes the sidecar and drops it when it retires
    /// the segment; `recover` rebuilds the set from the store's listing.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub payload_segments: BTreeSet<String>,
    /// The live segments that have a `vec-<field>.bin`, by named vector field,
    /// on the same terms as [`payload_segments`](Self::payload_segments): a
    /// segment not listed for a field has no vectors for it and a read does
    /// not ask; a listed one whose object is gone is a stale read. A manifest
    /// without the field lists none, which is right below WAL level 14.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_segments: BTreeMap<String, BTreeSet<String>>,
    /// The index built for each live segment over a named vector field, by
    /// field and then segment id. Its object is
    /// `segments/<id>/vindex-<field>-<generation>.bin`. A segment or field not
    /// listed has none and is searched flat. A manifest without the field has
    /// none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named_indexes: BTreeMap<String, BTreeMap<String, IndexEntry>>,
}

impl Manifest {
    /// Whether this manifest lists `slot`'s object for `segment`. Sparse
    /// vectors are not listed: a segment may be read without them.
    pub(crate) fn lists(&self, segment: &str, slot: &Slot) -> bool {
        match slot {
            Slot::Sparse => false,
            Slot::Payload => self.payload_segments.contains(segment),
            Slot::Named(field) => self
                .named_segments
                .get(field)
                .is_some_and(|segments| segments.contains(segment)),
        }
    }

    /// Record that `slot`'s object was written for `segment`.
    pub(crate) fn list(&mut self, segment: &str, slot: &Slot) {
        match slot {
            Slot::Sparse => {}
            Slot::Payload => {
                self.payload_segments.insert(segment.to_owned());
            }
            Slot::Named(field) => {
                self.named_segments
                    .entry(field.clone())
                    .or_default()
                    .insert(segment.to_owned());
            }
        }
    }
}

/// Which index object belongs to a segment: the object is
/// `segments/<id>/index-<generation>.bin` and was built by the algorithm
/// `kind`.
///
/// JSON form: `{"gen": 1, "kind": "sq8"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexEntry {
    /// Starts at 1 and goes up by one each time the segment is re-indexed, so a
    /// rebuild never overwrites the object a reader may be using. (`gen` is a
    /// reserved word in Rust 2024, hence the rename.)
    #[serde(rename = "gen")]
    pub generation: u32,
    /// The algorithm's name, `sq8` for the only one built so far. A name this
    /// build does not know is left alone, never guessed at.
    pub kind: String,
}

/// Which sparse inverted-index object belongs to a segment: the object is
/// `segments/<id>/sparse-idx-<generation>.bin`. Unlike
/// [`IndexEntry`] there is no `kind` — one algorithm, an inverted index over
/// term-weight pairs.
///
/// JSON form: `{"gen": 1}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseIndexEntry {
    /// Starts at 1 and goes up by one each time the segment's sparse index is
    /// rebuilt, so a rebuild never overwrites the object a reader may be
    /// using.
    #[serde(rename = "gen")]
    pub generation: u32,
}

/// Which attribute index object belongs to a segment: the object is
/// `segments/<id>/attr-idx-<generation>.bin`. Like [`SparseIndexEntry`] there
/// is no `kind`: which fields are indexed comes from the namespace's
/// `AttrSchema`, not from a per-build choice.
///
/// JSON form: `{"gen": 1}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrIndexEntry {
    /// Starts at 1 and goes up by one each time the segment's attribute
    /// index is rebuilt, so a rebuild never overwrites the object a reader
    /// may be using.
    #[serde(rename = "gen")]
    pub generation: u32,
}

impl Manifest {
    /// A fresh manifest for a new namespace: current format version, no
    /// segments, nothing folded, the newest WAL format this build writes and
    /// the segment level new namespaces start at ([`DEFAULT_SEGMENT_FORMAT`]).
    pub fn new(schema: Schema) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            generation: 1,
            schema,
            live_segments: Vec::new(),
            wal_folded_through: 0,
            wal_format: wal::FORMAT_VERSION,
            segment_format: DEFAULT_SEGMENT_FORMAT,
            indexes: BTreeMap::new(),
            sparse_indexes: BTreeMap::new(),
            attr_indexes: BTreeMap::new(),
            payload_segments: BTreeSet::new(),
            named_segments: BTreeMap::new(),
            named_indexes: BTreeMap::new(),
        }
    }
}

/// Object key of a namespace's manifest: `<namespace>/manifest/current.json`.
///
/// Does not validate `namespace`; that is [`Namespace`](crate::Namespace)'s job.
pub fn manifest_path(namespace: &str) -> Path {
    Path::from(format!("{namespace}/manifest/current.json"))
}

/// Serialize to JSON bytes, tagging any failure with a label instead of a key
/// since the object has not been written yet.
fn encode(manifest: &Manifest) -> Result<Bytes> {
    serde_json::to_vec(manifest)
        .map(Bytes::from)
        .map_err(|source| ItzmaError::Serde {
            path: "manifest".into(),
            source,
        })
}

/// Write the manifest for a new namespace, failing if one already exists.
///
/// Uses `PutMode::Create` (put-if-absent), which the store performs
/// atomically. When several callers race to create the same id, exactly one
/// succeeds and the rest see [`ItzmaError::NamespaceExists`].
///
/// # Errors
///
/// - [`ItzmaError::NamespaceExists`] if the manifest is already there.
/// - [`ItzmaError::Storage`] for any other backend failure.
///
/// # Examples
///
/// ```
/// # #[tokio::main]
/// # async fn main() -> itzma_core::Result<()> {
/// use itzma_core::manifest::{self, Manifest};
/// use itzma_core::{ItzmaError, Metric, Schema};
/// use object_store::memory::InMemory;
///
/// let store = InMemory::new();
/// let m = Manifest::new(Schema::new(3, Metric::Cosine));
///
/// manifest::create(&store, "docs", &m).await?;
/// let again = manifest::create(&store, "docs", &m).await;
/// assert!(matches!(again, Err(ItzmaError::NamespaceExists(_))));
/// # Ok(())
/// # }
/// ```
pub async fn create(store: &dyn ObjectStore, namespace: &str, manifest: &Manifest) -> Result<()> {
    let opts = PutOptions::from(PutMode::Create);
    match store
        .put_opts(&manifest_path(namespace), encode(manifest)?.into(), opts)
        .await
    {
        Ok(_) => Ok(()),
        Err(object_store::Error::AlreadyExists { .. }) => {
            Err(ItzmaError::NamespaceExists(namespace.to_string()))
        }
        Err(e) => Err(e.into()),
    }
}

/// Read and decode the manifest, returning it with the version token needed
/// to update it conditionally.
///
/// The returned [`UpdateVersion`] carries the object's ETag and version id,
/// whichever the backend provides. Hand it to `PutMode::Update` to say "only
/// write if nobody changed this since I read it".
///
/// # Errors
///
/// - [`ItzmaError::NamespaceNotFound`] if there is no manifest.
/// - [`ItzmaError::Serde`] if the object is not valid manifest JSON. The error
///   names the object key.
/// - [`ItzmaError::UnsupportedFormat`] if `format_version` is not
///   [`FORMAT_VERSION`].
/// - [`ItzmaError::WalFormatTooNew`] if `wal_format` is above what this build
///   reads. Every operation on a namespace starts here, so this is the one
///   place an older build is turned away, and it has written nothing yet.
/// - [`ItzmaError::SegmentFormatTooNew`] if `segment_format` is above what this
///   build reads. Checked after the WAL level, and turned away the same way.
/// - [`ItzmaError::Storage`] for any other backend failure.
pub async fn load(store: &dyn ObjectStore, namespace: &str) -> Result<(Manifest, UpdateVersion)> {
    let path = manifest_path(namespace);
    let result = match store.get(&path).await {
        Ok(r) => r,
        Err(object_store::Error::NotFound { .. }) => {
            return Err(ItzmaError::NamespaceNotFound(namespace.to_string()));
        }
        Err(e) => return Err(e.into()),
    };
    let version = UpdateVersion {
        e_tag: result.meta.e_tag.clone(),
        version: result.meta.version.clone(),
    };
    let bytes = result.bytes().await?;
    let manifest = decode_checked(&path, &bytes)?;
    Ok((manifest, version))
}

/// Apply format gates before decoding fields a newer build may have added.
fn decode_checked(path: &Path, bytes: &[u8]) -> Result<Manifest> {
    let serde = |source| ItzmaError::Serde {
        path: path.to_string(),
        source,
    };
    #[derive(Deserialize)]
    struct Levels {
        format_version: u32,
        wal_format: u32,
    }
    let levels: Levels = serde_json::from_slice(bytes).map_err(serde)?;
    if levels.format_version != FORMAT_VERSION {
        return Err(ItzmaError::UnsupportedFormat {
            version: levels.format_version,
        });
    }
    wal::check_level(levels.wal_format)?;
    let manifest: Manifest = serde_json::from_slice(bytes).map_err(serde)?;
    if manifest.segment_format > SEGMENT_FORMAT_VERSION {
        return Err(ItzmaError::SegmentFormatTooNew {
            found: manifest.segment_format,
            supported: SEGMENT_FORMAT_VERSION,
        });
    }
    Ok(manifest)
}

/// Atomically change the manifest, unless the closure declines.
///
/// Like [`update`], each round loads the current manifest and applies `f`, and
/// writes the result back with `PutMode::Update` tied to the version that was
/// read. A lost race restarts the round from a fresh read. The closure may
/// therefore run several times and **must be re-runnable**.
///
/// The closure returns `true` to publish its change and `false` to decline.
/// Declining writes nothing and returns `Ok(None)`. Compaction uses this to
/// say "publish my segment only if the manifest still looks the way it did
/// when I planned it".
///
/// # Errors
///
/// Same as [`update`]: [`ItzmaError::ManifestContention`] after 32 lost
/// rounds, anything [`load`] can return, and [`ItzmaError::Storage`] for
/// backend failures other than a lost race.
///
/// # Examples
///
/// ```
/// # #[tokio::main]
/// # async fn main() -> itzma_core::Result<()> {
/// use itzma_core::manifest::{self, Manifest};
/// use itzma_core::{Metric, Schema};
/// use object_store::memory::InMemory;
///
/// let store = InMemory::new();
/// manifest::create(&store, "docs", &Manifest::new(Schema::new(3, Metric::L2))).await?;
///
/// // Publish only if nothing has been folded yet.
/// let first = manifest::update_if(&store, "docs", |m| {
///     if m.wal_folded_through != 0 {
///         return false;
///     }
///     m.wal_folded_through = 4;
///     true
/// })
/// .await?;
/// assert_eq!(first.map(|m| m.wal_folded_through), Some(4));
///
/// // The same call now declines.
/// let second = manifest::update_if(&store, "docs", |m| m.wal_folded_through == 0).await?;
/// assert!(second.is_none());
/// # Ok(())
/// # }
/// ```
pub async fn update_if<F>(
    store: &dyn ObjectStore,
    namespace: &str,
    mut f: F,
) -> Result<Option<Manifest>>
where
    F: FnMut(&mut Manifest) -> bool,
{
    let path = manifest_path(namespace);
    for _ in 0..MAX_UPDATE_ATTEMPTS {
        let (mut manifest, version) = load(store, namespace).await?;
        let generation = manifest.generation;
        if !f(&mut manifest) {
            return Ok(None);
        }
        manifest.generation = generation
            .checked_add(1)
            .ok_or_else(|| ItzmaError::CorruptManifest("manifest generation overflow".into()))?;
        let opts = PutOptions::from(PutMode::Update(version));
        match store.put_opts(&path, encode(&manifest)?.into(), opts).await {
            Ok(_) => return Ok(Some(manifest)),
            Err(object_store::Error::Precondition { .. }) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(ItzmaError::ManifestContention {
        attempts: MAX_UPDATE_ATTEMPTS,
    })
}

/// Atomically change the manifest by read, modify, conditional write.
///
/// Each round loads the current manifest, applies `f` to it, and writes the
/// result back with `PutMode::Update` tied to the version that was read. If
/// another writer got in first the store answers with a precondition failure,
/// and the round restarts from a fresh read, so `f` runs again on the new
/// contents. That means `f` may be called several times and **must be
/// re-runnable**: derive the change from the manifest it is given, and do not
/// carry state between calls.
///
/// The winning manifest is returned. After [`MAX_UPDATE_ATTEMPTS`] lost rounds
/// the call gives up. Use [`update_if`] when the change should be abandoned
/// if the manifest is no longer what the caller expected.
///
/// # Errors
///
/// - [`ItzmaError::ManifestContention`] after 32 lost rounds.
/// - Anything [`load`] can return.
/// - [`ItzmaError::Storage`] if the backend rejects the write for any reason
///   other than a lost race. `LocalFileSystem` does not implement conditional
///   update, so on that backend this is always a `NotImplemented` storage
///   error. Use `InMemory` or a cloud store.
///
/// # Examples
///
/// ```
/// # #[tokio::main]
/// # async fn main() -> itzma_core::Result<()> {
/// use itzma_core::manifest::{self, Manifest};
/// use itzma_core::{Metric, Schema};
/// use object_store::memory::InMemory;
///
/// let store = InMemory::new();
/// let m = Manifest::new(Schema::new(3, Metric::L2));
/// manifest::create(&store, "docs", &m).await?;
///
/// let updated = manifest::update(&store, "docs", |m| m.wal_folded_through += 1).await?;
/// assert_eq!(updated.wal_folded_through, 1);
/// # Ok(())
/// # }
/// ```
pub async fn update<F>(store: &dyn ObjectStore, namespace: &str, mut f: F) -> Result<Manifest>
where
    F: FnMut(&mut Manifest),
{
    let outcome = update_if(store, namespace, |m| {
        f(m);
        true
    })
    .await?;
    match outcome {
        Some(manifest) => Ok(manifest),
        None => unreachable!("the closure above always accepts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newer_wal_level_is_refused_before_the_schema_is_parsed() {
        let mut json =
            serde_json::to_value(Manifest::new(Schema::new(2, crate::Metric::L2))).unwrap();
        json["wal_format"] = 99.into();
        json["schema"]["attrs"] = serde_json::json!({"where": "geo_polygon_from_the_future"});
        let bytes = serde_json::to_vec(&json).unwrap();
        let err = decode_checked(&manifest_path("docs"), &bytes).unwrap_err();
        assert!(
            matches!(err, ItzmaError::WalFormatTooNew { found: 99, .. }),
            "{err:?}"
        );
    }
    #[test]
    fn payload_segments_are_left_out_when_empty_and_round_trip_when_not() {
        let mut m = Manifest::new(Schema::new(3, crate::document::Metric::L2));
        assert!(
            !serde_json::to_string(&m)
                .unwrap()
                .contains("payload_segments")
        );
        m.payload_segments.insert("0001-0002".into());
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains(r#""payload_segments":["0001-0002"]"#));
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.payload_segments, m.payload_segments);
    }

    #[test]
    fn a_fresh_manifest_has_an_empty_attr_indexes_map() {
        let m = Manifest::new(Schema::new(3, crate::document::Metric::L2));
        assert!(m.attr_indexes.is_empty());
    }

    #[test]
    fn attr_indexes_defaults_when_the_field_is_missing_from_json() {
        let json = r#"{
            "format_version": 1,
            "schema": {"dim": 3, "metric": "l2"},
            "live_segments": [],
            "wal_folded_through": 0,
            "wal_format": 5,
            "segment_format": 2
        }"#;
        let m: Manifest = serde_json::from_str(json).unwrap();
        assert!(m.attr_indexes.is_empty());
    }

    #[test]
    fn attr_indexes_round_trips_with_its_gen_rename() {
        let mut m = Manifest::new(Schema::new(3, crate::document::Metric::L2));
        m.attr_indexes
            .insert("0001-0002".to_string(), AttrIndexEntry { generation: 1 });
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains(r#""attr_indexes":{"0001-0002":{"gen":1}}"#));
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back, m);
    }
}
