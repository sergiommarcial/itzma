//! The geo point value. Distances and boxes over it are `crate::document::geo`.

use serde::{Deserialize, Serialize};

use crate::error::{ItzmaError, Result};

/// A point on the sphere: latitude and longitude in degrees.
///
/// **Experimental**: the type, the geo filters, the returned
/// distance and their storage (the format 3 column, gate level 12) may
/// change.
///
/// Records that want geo filters to skip blocks without a spatial index can
/// choose ids that sort by place (a geohash or a region code first):
/// segments are sorted by id, so only then are a block's points close
/// together.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeoPoint {
    /// Latitude, -90 to 90.
    pub lat: f64,
    /// Longitude, -180 to 180; 180 and -180 are the same meridian.
    pub lon: f64,
}

impl GeoPoint {
    /// A point, checked: both finite, `lat` in [-90, 90], `lon` in
    /// [-180, 180].
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidAttrs`] for a value out of range or not finite.
    pub fn new(lat: f64, lon: f64) -> Result<Self> {
        if !lat.is_finite() || !lon.is_finite() {
            return Err(ItzmaError::InvalidAttrs(
                "a geo point's latitude and longitude must be finite",
            ));
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err(ItzmaError::InvalidAttrs("a latitude is outside -90 to 90"));
        }
        if !(-180.0..=180.0).contains(&lon) {
            return Err(ItzmaError::InvalidAttrs(
                "a longitude is outside -180 to 180",
            ));
        }
        Ok(Self { lat, lon })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_range_points_are_refused() {
        for (lat, lon) in [
            (91.0, 0.0),
            (-90.5, 0.0),
            (0.0, 180.5),
            (0.0, -181.0),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(
                matches!(GeoPoint::new(lat, lon), Err(ItzmaError::InvalidAttrs(_))),
                "{lat}, {lon}"
            );
        }
        assert!(GeoPoint::new(90.0, -180.0).is_ok());
    }
}
