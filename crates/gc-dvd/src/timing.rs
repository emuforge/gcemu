//! GameCube Constant Angular Velocity (CAV) optical drive timing physics.
//!
//! Ported from Dolphin `Core/HW/DVD/DVDMath.cpp` (GameCube miniDVD parameters
//! only, excluding Wii dual-layer speeds).

use gc_types::{Cycle, GEKKO_HZ};

/// Reference single-layer spiral density denominator (`0x1_1824_0000` bytes).
///
/// GameCube miniDVDs share the exact physical track pitch and pit density of
/// full-size 12 cm DVDs, stopping at the 38 mm outer radius (~1.46 GB).
const REFERENCE_LAYER_SIZE: f64 = 0x0001_1824_0000u64 as f64;

/// Inner data radius on disc: 24 mm.
const DVD_INNER_RADIUS: f64 = 0.024;

/// Reference 12 cm outer radius used for density normalization: 58 mm.
const REFERENCE_OUTER_RADIUS: f64 = 0.058;

/// GameCube 8 cm miniDVD outer data radius: 38 mm.
const GC_OUTER_RADIUS: f64 = 0.038;

/// Spiral track pitch: 0.74 micrometers.
const DVD_TRACK_PITCH: f64 = 0.000_000_74;

/// GameCube inner read speed (~2.10 MiB/s).
const GC_INNER_READ_SPEED: f64 = 1024.0 * 1024.0 * 2.1;

/// GameCube outer read speed (~3.325 MiB/s).
const GC_OUTER_READ_SPEED: f64 = 1024.0 * 1024.0 * 3.325;

/// GameCube constant angular velocity rotation rate (~3x DVD = 28.5 rev/s).
const GC_ROTATIONS_PER_SECOND: f64 = 28.5;

const SHORT_SEEK_MAX_DISTANCE: f64 = 0.001; // 1 mm
const SHORT_SEEK_CONSTANT: f64 = 0.035; // s
const SHORT_SEEK_VELOCITY_INVERSE: f64 = 50.0; // s/m
const LONG_SEEK_CONSTANT: f64 = 0.075; // s
const LONG_SEEK_VELOCITY_INVERSE: f64 = 4.5; // s/m

/// Computes the physical radial position (in meters) on a GameCube miniDVD for
/// logical byte `offset`.
#[must_use]
pub fn physical_disc_position(offset: u64) -> f64 {
    let frac = (offset as f64) / REFERENCE_LAYER_SIZE;
    let r2 = frac
        * (REFERENCE_OUTER_RADIUS * REFERENCE_OUTER_RADIUS - DVD_INNER_RADIUS * DVD_INNER_RADIUS)
        + DVD_INNER_RADIUS * DVD_INNER_RADIUS;
    r2.sqrt()
}

/// Computes head seek time (in seconds) between two disc byte offsets.
#[must_use]
pub fn seek_time_secs(offset_from: u64, offset_to: u64) -> f64 {
    let pos_from = physical_disc_position(offset_from);
    let pos_to = physical_disc_position(offset_to);
    let distance = (pos_from - pos_to).abs();
    if distance < SHORT_SEEK_MAX_DISTANCE {
        distance * SHORT_SEEK_VELOCITY_INVERSE + SHORT_SEEK_CONSTANT
    } else {
        distance * LONG_SEEK_VELOCITY_INVERSE + LONG_SEEK_CONSTANT
    }
}

/// Computes rotational latency (in seconds) at disc byte `offset` starting from
/// elapsed drive time `time_secs`.
#[must_use]
pub fn rotational_latency_secs(offset: u64, time_secs: f64) -> f64 {
    let target_angle = (physical_disc_position(offset) / DVD_TRACK_PITCH).rem_euclid(1.0);
    let start_angle = (time_secs * GC_ROTATIONS_PER_SECOND).rem_euclid(1.0);
    let diff = (target_angle - start_angle).rem_euclid(1.0);
    diff / GC_ROTATIONS_PER_SECOND
}

/// Computes raw optical read duration (in seconds) for `length` bytes at `offset`
/// on a GameCube CAV miniDVD drive.
#[must_use]
pub fn raw_read_time_secs(offset: u64, length: u64) -> f64 {
    let mid = offset.saturating_add(length / 2);
    let radius = physical_disc_position(mid).clamp(DVD_INNER_RADIUS, GC_OUTER_RADIUS);
    let speed = (radius - DVD_INNER_RADIUS) / (GC_OUTER_RADIUS - DVD_INNER_RADIUS)
        * (GC_OUTER_READ_SPEED - GC_INNER_READ_SPEED)
        + GC_INNER_READ_SPEED;
    (length as f64) / speed
}

/// Converts a non-negative duration in seconds to 486 MHz Gekko CPU [`Cycle`]s.
#[must_use]
pub fn secs_to_gekko_cycles(secs: f64) -> Cycle {
    if secs <= 0.0 || !secs.is_finite() {
        return 0;
    }
    (secs * (GEKKO_HZ as f64)) as Cycle
}
