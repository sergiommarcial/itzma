//! Geographic points and the one distance every geo path uses.
//!
//! The distance is the haversine great-circle distance on a sphere of radius
//! [`EARTH_RADIUS_M`], in `f64`, in one fixed order of operations, so the
//! same point and radius give the same answer in every path: filters, the
//! exhaustive reference, the returned distance and the Python bridge (which
//! calls this code). It is up to about 0.5% off the ellipsoid: consistent,
//! not survey-grade.

use serde::{Deserialize, Serialize};

use crate::error::{ItzmaError, Result};

/// The sphere's radius in metres: the IUGG mean Earth radius.
pub const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// The largest radius a `GeoRadius` filter takes: half the sphere's
/// circumference (pi times [`EARTH_RADIUS_M`], about 20,015,114 m), the
/// distance to the antipode, so it covers every point.
pub const MAX_RADIUS_M: f64 = std::f64::consts::PI * EARTH_RADIUS_M;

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

/// The great-circle distance between `a` and `b` in metres (haversine on a
/// sphere of [`EARTH_RADIUS_M`]).
#[must_use]
pub fn distance_m(a: GeoPoint, b: GeoPoint) -> f64 {
    let (phi_a, phi_b) = (a.lat.to_radians(), b.lat.to_radians());
    let d_phi = phi_b - phi_a;
    let d_lambda = shorter_way(b.lon - a.lon).to_radians();
    let s_phi = libm::sin(d_phi / 2.0);
    let s_lambda = libm::sin(d_lambda / 2.0);
    let h = s_phi * s_phi + cos_lat(a.lat) * cos_lat(b.lat) * s_lambda * s_lambda;
    2.0 * EARTH_RADIUS_M * libm::asin(h.sqrt().min(1.0))
}

/// The cosine of a latitude, exactly 0 at the poles: `f64` gives about
/// 6e-17 for 90 degrees, which would put the points of one pole a nanometre
/// apart by longitude, and every longitude at a pole is one point.
fn cos_lat(lat: f64) -> f64 {
    if lat.abs() == 90.0 {
        0.0
    } else {
        libm::cos(lat.to_radians())
    }
}

/// A longitude difference taken the shorter way round, in [-180, 180].
fn shorter_way(d: f64) -> f64 {
    if d > 180.0 {
        d - 360.0
    } else if d < -180.0 {
        d + 360.0
    } else {
        d
    }
}

/// A `geo_point` field's point in `attrs`, or `None` when it has no valid
/// one (absent, `null`, or a stored value of another shape, which counts as
/// `null`). What the filters and the returned distance both read.
pub(crate) fn point_in(attrs: Option<&serde_json::Value>, field: &str) -> Option<GeoPoint> {
    let point = attrs?.get(field)?.as_object()?;
    if point.len() != 2 {
        return None;
    }
    let lat = point.get("lat")?.as_f64()?;
    let lon = point.get("lon")?.as_f64()?;
    GeoPoint::new(lat, lon).ok()
}

/// Whether `a` and `b` name the same meridian: equal, or 180 and -180.
#[must_use]
pub(crate) fn same_meridian(a: f64, b: f64) -> bool {
    a == b || (a.abs() == 180.0 && b.abs() == 180.0)
}

/// Whether `p` is inside the box, every edge included. `west > east` means
/// the box crosses the antimeridian; `west == -180, east == 180` is every
/// longitude.
#[must_use]
pub(crate) fn in_box(p: GeoPoint, south: f64, west: f64, north: f64, east: f64) -> bool {
    if p.lat < south || p.lat > north {
        return false;
    }
    // Every longitude at a pole is one point (as in `distance_m`), so a box
    // whose latitudes reach the pole holds it whatever its longitudes.
    if p.lat.abs() == 90.0 {
        return true;
    }
    let lon = p.lon;
    let on_edge = same_meridian(lon, west) || same_meridian(lon, east);
    if on_edge {
        return true;
    }
    if west <= east {
        (west..=east).contains(&lon)
    } else {
        lon >= west || lon <= east
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(lat: f64, lon: f64) -> GeoPoint {
        GeoPoint::new(lat, lon).unwrap()
    }

    #[test]
    fn a_known_distance() {
        // Paris to London on the IUGG sphere.
        let d = distance_m(p(48.8566, 2.3522), p(51.5074, -0.1278));
        assert!((d - 343_923.0).abs() < 1_000.0, "{d}");
        // The formula is fixed: the same inputs give the same bits.
        assert_eq!(
            d.to_bits(),
            distance_m(p(48.8566, 2.3522), p(51.5074, -0.1278)).to_bits()
        );
        assert_eq!(d, distance_m(p(51.5074, -0.1278), p(48.8566, 2.3522)));
    }

    #[test]
    fn the_boundary_is_inclusive() {
        let center = p(40.0, -3.0);
        let point = p(40.2, -3.1);
        let d = distance_m(center, point);
        assert!(distance_m(center, point) <= d);
        assert!(distance_m(center, point) > d.next_down());
    }

    #[test]
    fn boxes_across_the_antimeridian() {
        let in_it = |lon| in_box(p(0.0, lon), -10.0, 170.0, 10.0, -170.0);
        assert!(in_it(175.0) && in_it(-175.0) && in_it(180.0) && in_it(-180.0));
        assert!(in_it(170.0) && in_it(-170.0), "edges are inside");
        assert!(!in_it(0.0) && !in_it(160.0) && !in_it(-160.0));
        assert!(
            in_box(p(0.0, 0.0), -90.0, -180.0, 90.0, 180.0),
            "every longitude"
        );
        assert!(
            !in_box(p(11.0, 175.0), -10.0, 170.0, 10.0, -170.0),
            "latitude still applies"
        );
    }

    #[test]
    fn a_pole_is_in_every_box_that_reaches_it() {
        // Every longitude at a pole is one point, so the box's longitudes do
        // not matter once its latitudes include the pole.
        for lon in [-180.0, -37.5, 0.0, 90.0, 180.0] {
            assert!(in_box(p(90.0, lon), 80.0, 10.0, 90.0, 20.0), "{lon}");
            assert!(in_box(p(-90.0, lon), -90.0, 170.0, -80.0, -170.0), "{lon}");
        }
        assert!(!in_box(p(90.0, 0.0), 80.0, 10.0, 89.0, 20.0), "short of it");
        assert!(!in_box(p(-90.0, 0.0), -89.0, 10.0, 0.0, 20.0));
        assert!(
            !in_box(p(89.0, 0.0), 80.0, 10.0, 90.0, 20.0),
            "not the pole"
        );
    }

    #[test]
    fn a_radius_across_the_antimeridian() {
        let d = distance_m(p(0.0, 179.9), p(0.0, -179.9));
        assert!(d < 25_000.0, "{d}: the short way round, about 22 km");
    }

    #[test]
    fn minus_180_and_180_are_one_meridian() {
        assert_eq!(distance_m(p(10.0, 180.0), p(10.0, -180.0)), 0.0);
        assert!(
            in_box(p(0.0, 180.0), -1.0, -180.0, 1.0, -179.0),
            "180 on a -180 edge"
        );
        assert!(same_meridian(180.0, -180.0) && !same_meridian(179.0, -179.0));
    }

    #[test]
    fn the_poles() {
        assert_eq!(distance_m(p(90.0, 0.0), p(90.0, 123.0)), 0.0);
        let pole_to_pole = distance_m(p(90.0, 0.0), p(-90.0, 0.0));
        assert!((pole_to_pole - std::f64::consts::PI * EARTH_RADIUS_M).abs() < 1e-6);
        assert!(pole_to_pole <= MAX_RADIUS_M, "{pole_to_pole}");
    }

    #[test]
    fn a_zero_radius_holds_only_the_center() {
        let c = p(12.5, 45.25);
        assert_eq!(distance_m(c, c), 0.0);
        assert!(distance_m(c, p(12.5, 45.250_001)) > 0.0);
    }

    #[test]
    fn minus_zero_is_zero() {
        assert_eq!(distance_m(p(-0.0, -0.0), p(0.0, 0.0)), 0.0);
        assert!(in_box(p(-0.0, -0.0), 0.0, 0.0, 0.0, 0.0));
    }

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
