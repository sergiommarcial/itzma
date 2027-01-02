//! Zone maps for version 3 attribute blocks: per block and field,
//! the column's byte range and its statistics. Written and checked from 5a,
//! read from 5b.

use std::cmp::Ordering;

use super::Reader;
use super::columns::{ColumnBlock, Field, Numbers, Texts, Values, tag};
use super::v2::corrupt;
use crate::document::attrs::AttrType;
use crate::error::Result;

/// Longest `min` or `max` a string zone keeps.
pub(crate) const ZONE_STRING_BYTES: usize = 32;

/// The zone block of a free-form (JSON) attribute block: no entries.
pub(crate) fn encode_empty_zone(out: &mut Vec<u8>) {
    out.extend_from_slice(&0u32.to_le_bytes());
}

/// Append `block`'s zone block, its columns at `ranges`, to `out`.
pub(crate) fn encode_zone(block: &ColumnBlock, ranges: &[(u32, u32)], out: &mut Vec<u8>) {
    let mut entries = Vec::new();
    for ((field, column), (offset, len)) in block.fields().iter().zip(block.columns()).zip(ranges) {
        entries.push(tag(field.ty));
        entries.extend_from_slice(&offset.to_le_bytes());
        entries.extend_from_slice(&len.to_le_bytes());
        let nulls = (block.rows() - column.valued.count()) as u16;
        entries.extend_from_slice(&nulls.to_le_bytes());
        match &column.values {
            Values::Bool(bits) => {
                entries.extend_from_slice(&(bits.count() as u16).to_le_bytes());
            }
            Values::Number(numbers) => put_numbers(&mut entries, numbers),
            Values::Text(texts) => put_texts(&mut entries, texts),
            Values::NumberSet { ends, items } => {
                entries.extend_from_slice(&empties(ends).to_le_bytes());
                put_numbers(&mut entries, items);
            }
            Values::TextSet { ends, items } => {
                entries.extend_from_slice(&empties(ends).to_le_bytes());
                put_texts(&mut entries, items);
            }
            // The block's bounding box: latitude min and max, then
            // longitude. Points on both sides of the antimeridian
            // make a wide longitude range, conservative and still correct.
            Values::Geo { lat, lon } => {
                put_numbers(&mut entries, lat);
                put_numbers(&mut entries, lon);
            }
        }
    }
    // A block of at most 256 rows and 256 fields stays far below 4 GiB.
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&entries);
}

fn empties(ends: &[u32]) -> u16 {
    ends.windows(2).filter(|p| p[0] == p[1]).count() as u16
}

/// The value a predicate compares, with `-0.0` as `0.0` so both zeros are one
/// point.
fn comparable(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn put_numbers(out: &mut Vec<u8>, numbers: &Numbers) {
    let mut values = (0..numbers.len()).map(|j| comparable(numbers.as_f64(j)));
    let Some(first) = values.next() else { return };
    let (min, max) = values.fold((first, first), |(lo, hi), x| {
        (
            if x.total_cmp(&lo) == Ordering::Less {
                x
            } else {
                lo
            },
            if x.total_cmp(&hi) == Ordering::Greater {
                x
            } else {
                hi
            },
        )
    });
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
}

/// The longest prefix of `s` of at most [`ZONE_STRING_BYTES`] bytes that ends
/// on a character boundary.
fn cut(s: &str) -> &str {
    if s.len() <= ZONE_STRING_BYTES {
        return s;
    }
    let mut end = ZONE_STRING_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn put_texts(out: &mut Vec<u8>, texts: &Texts) {
    let mut values = (0..texts.len()).map(|j| texts.get(j));
    let Some(first) = values.next() else { return };
    let (min, max) = values.fold((first, first), |(lo, hi), s| (lo.min(s), hi.max(s)));
    let (min_cut, max_cut) = (cut(min), cut(max));
    out.push(u8::from(max_cut.len() < max.len()));
    for s in [min_cut, max_cut] {
        out.push(s.len() as u8);
        out.extend_from_slice(s.as_bytes());
    }
}

/// A geo column's bounding box in one block: the least and greatest latitude
/// and longitude of its points. A block holding points on both sides of the
/// antimeridian has a wide longitude range, which is conservative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GeoBox {
    pub(crate) south: f64,
    pub(crate) west: f64,
    pub(crate) north: f64,
    pub(crate) east: f64,
}

/// One block's statistics of a geo column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GeoZone {
    /// Rows without a point.
    pub(crate) nulls: u16,
    /// `None` when no row of the block has a point.
    pub(crate) bbox: Option<GeoBox>,
}

/// A text column's range in one block: the least and greatest value, each
/// cut to [`ZONE_STRING_BYTES`]. A cut `max` means "at most this prefix
/// followed by anything".
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TextZone {
    pub(crate) min: String,
    pub(crate) max: String,
    /// `max` was cut, so a value can sort above it while starting with it.
    pub(crate) max_cut: bool,
}

/// What one column's zone entry says besides its null count. A range is
/// `None` when the column holds no value (no element, for a set).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ZoneStats {
    /// The block's bounding box, `None` when no row has a point.
    Geo(Option<GeoBox>),
    /// Rows that are `true`; `false` is the valued rest.
    Bool {
        trues: u16,
    },
    Number(Option<(f64, f64)>),
    Text(Option<TextZone>),
    /// Valued rows holding no element, and the range over every element.
    NumberSet {
        empties: u16,
        range: Option<(f64, f64)>,
    },
    TextSet {
        empties: u16,
        range: Option<TextZone>,
    },
}

/// One field's entry in one zone block: where its column sits in the
/// attribute block, how many rows have no value, and its statistics.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ZoneEntry {
    /// The column's byte offset in the attribute block.
    pub(crate) offset: u32,
    /// The column's length in bytes.
    pub(crate) len: u32,
    /// Rows that are absent or `null`, which a predicate treats as null.
    pub(crate) nulls: u16,
    pub(crate) stats: ZoneStats,
}

impl ZoneEntry {
    /// Heap and inline bytes this entry holds, for the decoded cache.
    pub(crate) fn weight(&self) -> u64 {
        let text = |t: &Option<TextZone>| t.as_ref().map_or(0, |t| t.min.len() + t.max.len());
        let heap = match &self.stats {
            ZoneStats::Text(t) | ZoneStats::TextSet { range: t, .. } => text(t),
            _ => 0,
        };
        (std::mem::size_of::<Self>() + heap) as u64
    }
}

/// Every field's entry of one zone block of `rows` rows, in field order, as
/// [`encode_zone`] wrote them. The statistics are read as written: the whole
/// decoder recomputes and compares them, and a ranged read trusts them as it
/// trusts the Bloom filter. A statistic that cannot be true (more nulls than
/// rows, a range out of order, a bool count above the valued rows, a box off
/// the globe) is corrupt.
///
/// # Errors
///
/// [`crate::ItzmaError::CorruptSegment`] for a truncated or inconsistent
/// block.
pub(crate) fn decode_zone(
    path: &str,
    block: &[u8],
    fields: &[Field],
    rows: usize,
) -> Result<Vec<ZoneEntry>> {
    let mut r = Reader::new(path, block);
    let len = r.u32()? as usize;
    if len != r.remaining() {
        return Err(corrupt(
            path,
            "a zone block's length does not match its bytes",
        ));
    }
    let mut entries = Vec::with_capacity(fields.len());
    for f in fields {
        if r.u8()? != tag(f.ty) {
            return Err(corrupt(path, "a zone entry's tag is not its field's"));
        }
        let (offset, len) = (r.u32()?, r.u32()?);
        let nulls = r.u16()?;
        let valued = rows
            .checked_sub(usize::from(nulls))
            .ok_or_else(|| corrupt(path, "a zone counts more nulls than rows"))?;
        let stats = match f.ty {
            AttrType::Bool => {
                let trues = r.u16()?;
                if usize::from(trues) > valued {
                    return Err(corrupt(path, "a zone counts more trues than valued rows"));
                }
                ZoneStats::Bool { trues }
            }
            AttrType::GeoPoint => ZoneStats::Geo(if valued > 0 {
                let (south, north) = (r.f64()?, r.f64()?);
                let (west, east) = (r.f64()?, r.f64()?);
                let on_globe = south >= -90.0
                    && south <= north
                    && north <= 90.0
                    && west >= -180.0
                    && west <= east
                    && east <= 180.0;
                if !on_globe {
                    return Err(corrupt(path, "a geo zone's box is not a box on the globe"));
                }
                Some(GeoBox {
                    south,
                    west,
                    north,
                    east,
                })
            } else {
                None
            }),
            AttrType::Number => ZoneStats::Number(read_numbers(&mut r, path, valued > 0)?),
            AttrType::Text => ZoneStats::Text(read_texts(&mut r, path, valued > 0)?),
            AttrType::NumberSet | AttrType::TextSet => {
                let empties = r.u16()?;
                let filled = valued
                    .checked_sub(usize::from(empties))
                    .ok_or_else(|| corrupt(path, "a zone counts more empty sets than rows"))?;
                if f.ty == AttrType::NumberSet {
                    let range = read_numbers(&mut r, path, filled > 0)?;
                    ZoneStats::NumberSet { empties, range }
                } else {
                    let range = read_texts(&mut r, path, filled > 0)?;
                    ZoneStats::TextSet { empties, range }
                }
            }
        };
        entries.push(ZoneEntry {
            offset,
            len,
            nulls,
            stats,
        });
    }
    if r.remaining() != 0 {
        return Err(corrupt(path, "a zone block has bytes after its last entry"));
    }
    Ok(entries)
}

/// A geo field's entry as a [`GeoZone`], `None` for any other kind.
pub(crate) fn geo_zone(entry: Option<&ZoneEntry>) -> Option<GeoZone> {
    match entry? {
        ZoneEntry {
            nulls,
            stats: ZoneStats::Geo(bbox),
            ..
        } => Some(GeoZone {
            nulls: *nulls,
            bbox: *bbox,
        }),
        _ => None,
    }
}

fn read_numbers(r: &mut Reader<'_>, path: &str, present: bool) -> Result<Option<(f64, f64)>> {
    if !present {
        return Ok(None);
    }
    let (min, max) = (r.f64()?, r.f64()?);
    // A NaN has no order, so it is refused here too.
    if !matches!(
        min.partial_cmp(&max),
        Some(Ordering::Less | Ordering::Equal)
    ) {
        return Err(corrupt(path, "a number zone's range is not ordered"));
    }
    Ok(Some((min, max)))
}

fn read_texts(r: &mut Reader<'_>, path: &str, present: bool) -> Result<Option<TextZone>> {
    if !present {
        return Ok(None);
    }
    let flags = r.u8()?;
    if flags > 1 {
        return Err(corrupt(path, "a string zone has unknown flag bits"));
    }
    let part = |r: &mut Reader<'_>| -> Result<String> {
        let len = usize::from(r.u8()?);
        if len > ZONE_STRING_BYTES {
            return Err(corrupt(path, "a string zone bound is over the cut length"));
        }
        std::str::from_utf8(r.take(len)?)
            .map(str::to_owned)
            .map_err(|_| corrupt(path, "a string zone bound is not UTF-8"))
    };
    let (min, max) = (part(r)?, part(r)?);
    if min > max && flags == 0 {
        return Err(corrupt(path, "a string zone's range is not ordered"));
    }
    Ok(Some(TextZone {
        min,
        max,
        max_cut: flags == 1,
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::document::attrs::{AttrSchema, AttrType};
    use crate::error::ItzmaError;
    use crate::segment::columns::{ColumnBlock, fields_of};

    /// One geo field's statistics from one zone block.
    fn decode_geo(
        path: &str,
        block: &[u8],
        fields: &[Field],
        field: usize,
        rows: usize,
    ) -> Result<GeoZone> {
        if fields.get(field).map(|f| f.ty) != Some(AttrType::GeoPoint) {
            return Err(corrupt(path, "not a geo point"));
        }
        let entries = decode_zone(path, block, fields, rows)?;
        geo_zone(entries.get(field)).ok_or_else(|| corrupt(path, "no entry"))
    }

    fn zone_of(schema: AttrSchema, rows: &[Option<Value>]) -> Vec<u8> {
        let block = ColumnBlock::from_rows(&fields_of(&schema), rows).unwrap();
        let mut bytes = Vec::new();
        let ranges = block.encode(&mut bytes);
        let mut zone = Vec::new();
        encode_zone(&block, &ranges, &mut zone);
        zone
    }

    fn le16(v: u16) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn le32(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn le64f(v: f64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    #[test]
    fn a_number_column_keeps_nulls_min_and_max_with_negative_zero_as_zero() {
        let zone = zone_of(
            AttrSchema::new().field("n", AttrType::Number),
            &[
                Some(json!({"n": 3})),
                Some(json!({"n": -0.0})),
                None,
                Some(json!({"n": null})),
            ],
        );
        // Block: u32 count, objects (1 byte), then the column at offset 5:
        // present, valued (1 byte each), 2 kinds, 2 values = 20 bytes.
        let entry = [vec![1], le32(5), le32(20), le16(2), le64f(0.0), le64f(3.0)].concat();
        assert_eq!(zone, [le32(entry.len() as u32), entry].concat());
    }

    #[test]
    fn a_null_only_column_has_no_min_or_max() {
        let zone = zone_of(
            AttrSchema::new().field("n", AttrType::Number),
            &[Some(json!({"n": null})), None],
        );
        assert_eq!(zone[4], 1);
        assert_eq!(&zone[13..15], &le16(2)[..]);
        assert_eq!(zone.len(), 15);
    }

    #[test]
    fn bools_count_trues_and_nulls() {
        let zone = zone_of(
            AttrSchema::new().field("b", AttrType::Bool),
            &[
                Some(json!({"b": true})),
                Some(json!({"b": false})),
                Some(json!({})),
                Some(json!({"b": true})),
            ],
        );
        assert_eq!(&zone[13..], &[le16(1), le16(2)].concat()[..]);
    }

    #[test]
    fn strings_are_cut_on_a_character_boundary_and_a_cut_max_is_flagged() {
        let long = format!("{}é", "a".repeat(31)); // 33 bytes, é straddles 32
        let zone = zone_of(
            AttrSchema::new().field("s", AttrType::Text),
            &[Some(json!({"s": "b"})), Some(json!({"s": long}))],
        );
        let stats = &zone[13..];
        // nulls 0, flag 1 (max cut), min "a…é" cut to 31 bytes, max "b".
        assert_eq!(&stats[..2], &le16(0)[..]);
        assert_eq!(stats[2], 0, "the max, \"b\", is not cut");
        assert_eq!(stats[3] as usize, 31, "the min is cut before é");
        let max_at = 4 + 31;
        assert_eq!(&stats[max_at..], &[1, b'b'][..]);
        let zone = zone_of(
            AttrSchema::new().field("s", AttrType::Text),
            &[Some(json!({"s": long}))],
        );
        assert_eq!(zone[13 + 2], 1, "a single value that is cut is a cut max");
    }

    #[test]
    fn sets_count_empties_and_range_over_every_element() {
        let zone = zone_of(
            AttrSchema::new().field("ns", AttrType::NumberSet),
            &[
                Some(json!({"ns": []})),
                Some(json!({"ns": [4, -2]})),
                Some(json!({"ns": null})),
            ],
        );
        assert_eq!(
            &zone[13..],
            &[le16(1), le16(1), le64f(-2.0), le64f(4.0)].concat()[..]
        );
    }

    #[test]
    fn an_empty_zone_is_a_zero_length() {
        let mut out = Vec::new();
        encode_empty_zone(&mut out);
        assert_eq!(out, le32(0));
    }

    #[test]
    fn a_block_with_no_fields_has_an_empty_zone() {
        assert_eq!(
            zone_of(AttrSchema::new(), &[None, Some(json!({}))]),
            le32(0)
        );
    }

    fn mixed() -> AttrSchema {
        AttrSchema::new()
            .field("a_bool", AttrType::Bool)
            .field("b_num", AttrType::Number)
            .field("c_text", AttrType::Text)
            .field("d_tags", AttrType::TextSet)
            .field("e_nums", AttrType::NumberSet)
            .field("loc", AttrType::GeoPoint)
            .field("z_text", AttrType::Text)
    }

    fn mixed_rows() -> Vec<Option<Value>> {
        vec![
            Some(
                json!({"a_bool": true, "b_num": 1, "c_text": "x", "d_tags": ["p", "q"], "e_nums": [3],
                "loc": {"lat": 10.0, "lon": -20.0}, "z_text": "k"}),
            ),
            Some(
                json!({"b_num": null, "d_tags": [], "e_nums": [], "loc": {"lat": -5.5, "lon": 30.25}}),
            ),
            None,
            Some(json!({"loc": {"lat": 40.0, "lon": 179.5}, "c_text": "yy"})),
        ]
    }

    fn geo_of(schema: &AttrSchema, rows: &[Option<Value>], field: &str) -> Result<GeoZone> {
        let fields = fields_of(schema);
        let at = fields.iter().position(|f| f.name == field).unwrap();
        let zone = zone_of(schema.clone(), rows);
        decode_geo("seg", &zone, &fields, at, rows.len())
    }

    #[test]
    fn a_geo_column_zone_round_trips_among_every_other_kind_of_column() {
        let zone = geo_of(&mixed(), &mixed_rows(), "loc").unwrap();
        assert_eq!(zone.nulls, 1);
        assert_eq!(
            zone.bbox,
            Some(GeoBox {
                south: -5.5,
                west: -20.0,
                north: 40.0,
                east: 179.5
            })
        );
    }

    #[test]
    fn a_geo_column_with_no_points_has_no_box_and_counts_its_nulls() {
        let rows = vec![Some(json!({"loc": null})), None, Some(json!({}))];
        let zone = geo_of(&mixed(), &rows, "loc").unwrap();
        assert_eq!((zone.nulls, zone.bbox), (3, None));
    }

    #[test]
    fn a_set_column_of_only_empty_sets_and_a_text_column_before_it_are_skipped_right() {
        // The set holds no element, so it has no min and max; the geo column
        // after it must still be found.
        let schema = AttrSchema::new()
            .field("a", AttrType::TextSet)
            .field("b", AttrType::Text)
            .field("loc", AttrType::GeoPoint);
        let rows = vec![
            Some(json!({"a": [], "b": "hello", "loc": {"lat": 1.0, "lon": 2.0}})),
            Some(json!({"a": [], "loc": {"lat": 3.0, "lon": 4.0}})),
        ];
        let zone = geo_of(&schema, &rows, "loc").unwrap();
        assert_eq!(
            zone.bbox,
            Some(GeoBox {
                south: 1.0,
                west: 2.0,
                north: 3.0,
                east: 4.0
            })
        );
    }

    fn zone_and_ranges(schema: &AttrSchema, rows: &[Option<Value>]) -> (Vec<u8>, Vec<(u32, u32)>) {
        let block = ColumnBlock::from_rows(&fields_of(schema), rows).unwrap();
        let mut bytes = Vec::new();
        let ranges = block.encode(&mut bytes);
        let mut zone = Vec::new();
        encode_zone(&block, &ranges, &mut zone);
        (zone, ranges)
    }

    fn texts(min: &str, max: &str, max_cut: bool) -> Option<TextZone> {
        Some(TextZone {
            min: min.into(),
            max: max.into(),
            max_cut,
        })
    }

    #[test]
    fn a_zone_block_decodes_every_field_with_the_stats_the_encoder_wrote() {
        let schema = mixed();
        let rows = mixed_rows();
        let (zone, ranges) = zone_and_ranges(&schema, &rows);
        let entries = decode_zone("seg", &zone, &fields_of(&schema), rows.len()).unwrap();
        let stats: Vec<(u16, ZoneStats)> =
            entries.iter().map(|e| (e.nulls, e.stats.clone())).collect();
        assert_eq!(
            stats,
            vec![
                (3, ZoneStats::Bool { trues: 1 }),
                (3, ZoneStats::Number(Some((1.0, 1.0)))),
                (2, ZoneStats::Text(texts("x", "yy", false))),
                (
                    2,
                    ZoneStats::TextSet {
                        empties: 1,
                        range: texts("p", "q", false)
                    }
                ),
                (
                    2,
                    ZoneStats::NumberSet {
                        empties: 1,
                        range: Some((3.0, 3.0))
                    }
                ),
                (
                    1,
                    ZoneStats::Geo(Some(GeoBox {
                        south: -5.5,
                        west: -20.0,
                        north: 40.0,
                        east: 179.5
                    }))
                ),
                (3, ZoneStats::Text(texts("k", "k", false))),
            ]
        );
        let located: Vec<(u32, u32)> = entries.iter().map(|e| (e.offset, e.len)).collect();
        assert_eq!(located, ranges);
    }

    #[test]
    fn a_column_with_no_values_has_no_range_and_a_cut_max_is_flagged() {
        let schema = AttrSchema::new()
            .field("n", AttrType::Number)
            .field("t", AttrType::Text);
        let long = "é".repeat(40);
        let rows = vec![Some(json!({"t": "a"})), Some(json!({"t": long}))];
        let (zone, _) = zone_and_ranges(&schema, &rows);
        let entries = decode_zone("seg", &zone, &fields_of(&schema), rows.len()).unwrap();
        assert_eq!(
            (entries[0].nulls, entries[0].stats.clone()),
            (2, ZoneStats::Number(None))
        );
        let ZoneStats::Text(Some(text)) = &entries[1].stats else {
            panic!("a text range")
        };
        assert!(text.max_cut && text.max.len() <= ZONE_STRING_BYTES && long.starts_with(&text.max));
        assert_eq!(text.min, "a");
    }

    #[test]
    fn a_stat_that_cannot_be_true_is_corrupt() {
        let schema = AttrSchema::new().field("n", AttrType::Number);
        let rows = [Some(json!({"n": 1})), Some(json!({"n": 5}))];
        let fields = fields_of(&schema);
        let (zone, _) = zone_and_ranges(&schema, &rows);
        // min above max, then a NaN.
        for (min, max) in [(9.0, 5.0), (f64::NAN, 5.0), (1.0, f64::NAN)] {
            let mut bad = zone.clone();
            let at = bad.len() - 16;
            bad[at..at + 8].copy_from_slice(&min.to_le_bytes());
            bad[at + 8..].copy_from_slice(&max.to_le_bytes());
            assert!(
                matches!(
                    decode_zone("seg", &bad, &fields, 2),
                    Err(ItzmaError::CorruptSegment { .. })
                ),
                "{min} {max}"
            );
        }
        let flags = AttrSchema::new().field("b", AttrType::Bool);
        let (mut bad, _) = zone_and_ranges(&flags, &[Some(json!({"b": true})), None]);
        let at = bad.len() - 2;
        bad[at..].copy_from_slice(&le16(9));
        assert!(matches!(
            decode_zone("seg", &bad, &fields_of(&flags), 2),
            Err(ItzmaError::CorruptSegment { .. })
        ));
    }

    #[test]
    fn every_truncation_and_bit_flip_of_a_whole_zone_errors_or_decodes_never_panics() {
        let schema = mixed();
        let rows = mixed_rows();
        let fields = fields_of(&schema);
        let (zone, _) = zone_and_ranges(&schema, &rows);
        for cut in 0..zone.len() {
            assert!(
                decode_zone("seg", &zone[..cut], &fields, rows.len()).is_err(),
                "a zone cut to {cut} bytes decoded"
            );
        }
        for byte in 0..zone.len() {
            for bit in 0..8 {
                let mut bad = zone.clone();
                bad[byte] ^= 1 << bit;
                let _ = decode_zone("seg", &bad, &fields, rows.len());
            }
        }
    }

    #[test]
    fn a_field_that_is_not_a_geo_point_is_refused() {
        let err = geo_of(&mixed(), &mixed_rows(), "b_num").unwrap_err();
        assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err}");
    }

    #[test]
    fn every_truncation_and_bit_flip_of_a_geo_zone_errors_or_decodes_never_panics() {
        let schema = mixed();
        let rows = mixed_rows();
        let fields = fields_of(&schema);
        let at = fields.iter().position(|f| f.name == "loc").unwrap();
        let zone = zone_of(schema, &rows);
        for cut in 0..zone.len() {
            assert!(
                decode_geo("seg", &zone[..cut], &fields, at, rows.len()).is_err(),
                "a zone cut to {cut} bytes decoded"
            );
        }
        for byte in 0..zone.len() {
            for bit in 0..8 {
                let mut bad = zone.clone();
                bad[byte] ^= 1 << bit;
                let _ = decode_geo("seg", &bad, &fields, at, rows.len());
            }
        }
    }

    #[test]
    fn a_box_that_is_not_a_box_is_corrupt() {
        // South above north, and a latitude past the pole.
        for (lat, lon) in [
            ((5.0, 1.0), (0.0, 1.0)),
            ((0.0, 91.0), (0.0, 1.0)),
            ((0.0, 1.0), (3.0, 2.0)),
            ((0.0, 1.0), (0.0, 181.0)),
        ] {
            let schema = AttrSchema::new().field("loc", AttrType::GeoPoint);
            let fields = fields_of(&schema);
            let mut zone = zone_of(schema, &[Some(json!({"loc": {"lat": 0.0, "lon": 0.0}}))]);
            let at = zone.len() - 32;
            for (i, x) in [lat.0, lat.1, lon.0, lon.1].into_iter().enumerate() {
                zone[at + i * 8..at + i * 8 + 8].copy_from_slice(&f64::to_le_bytes(x));
            }
            assert!(
                matches!(
                    decode_geo("seg", &zone, &fields, 0, 1),
                    Err(ItzmaError::CorruptSegment { .. })
                ),
                "{lat:?} {lon:?}"
            );
        }
    }
}
