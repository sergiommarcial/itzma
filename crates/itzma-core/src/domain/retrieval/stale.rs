//! Whether a read failed only because the reader was behind: an object the
//! manifest named is gone or fenced.

use crate::dense;
use crate::document::payload;
use crate::error::ItzmaError;
use crate::{attr_index, segment, sparse, wal_codec};

/// True for an error that a fresh plan can answer.
pub(crate) fn is_stale_read(err: &ItzmaError) -> bool {
    segment::is_missing(err)
        || dense::is_index_missing(err)
        || sparse::is_index_missing(err)
        || attr_index::is_missing(err)
        || payload::is_missing(err)
        || dense::is_named_missing(err)
        || wal_codec::is_fenced(err)
}
