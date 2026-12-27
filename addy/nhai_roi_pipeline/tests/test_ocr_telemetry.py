"""Unit tests for OSD telemetry regex parsing, 'B' ('8' vs '3') disambiguation, and GPS prefix recovery."""

from __future__ import annotations

import math

from src.ocr_telemetry import (
    _postprocess_clip_gps_series,
    disambiguate_b_speed_series,
    parse_osd_text,
    sanitize_gps_series,
    smooth_speed_series,
)


def test_b_maps_strictly_to_8_in_timestamp_and_gps() -> None:
    """'B' must map strictly to '8' (never '3') in Timestamp, Latitude, and Longitude tokens."""
    p = parse_osd_text("CP PLUS 2026/06/22 12:2B:0B N 2B.63B134 E 77.40B062 B1KM/H")

    assert p.is_cp_plus is True
    assert p.osd_timestamp == "2026/06/22 12:28:08"
    assert p.lat is not None and math.isclose(p.lat, 28.638134, abs_tol=1e-7)
    assert p.lon is not None and math.isclose(p.lon, 77.408062, abs_tol=1e-7)
    # Single-frame parse emits default '8' reading (81.0) while storing the '3' alternative (31.0)
    assert p.speed_kmh == 81.0
    assert p.speed_alt_b3_kmh == 31.0


def test_b_speed_series_disambiguation_low_vs_high_cruise() -> None:
    """1 Hz series disambiguation must resolve 30->B1->32 to 31 and 80->B1->82 to 81."""
    # Case 1: White-bonnet glare at ~31 km/h (`30 -> B1 -> 32` -> `31`)
    seq_low = [parse_osd_text(t) for t in ("30KM/H", "B1KM/H", "32KM/H")]
    resolved_low = disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_low],
        [p.speed_alt_b3_kmh for p in seq_low],
        b_candidates_list=[p.speed_b_candidates for p in seq_low],
    )
    assert resolved_low == [30.0, 31.0, 32.0]

    # Case 2: Fast expressway cruise at ~81 km/h (`80 -> B1 -> 82` -> `81`)
    seq_high = [parse_osd_text(t) for t in ("80KM/H", "B1KM/H", "82KM/H")]
    resolved_high = disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_high],
        [p.speed_alt_b3_kmh for p in seq_high],
        b_candidates_list=[p.speed_b_candidates for p in seq_high],
    )
    assert resolved_high == [80.0, 81.0, 82.0]

    # Case 3: Second-digit 'B' (`37 -> 3B -> 39` -> `38`, whereas `32 -> 3B -> 34` -> `33`)
    seq_38 = [parse_osd_text(t) for t in ("37KM/H", "3BKM/H", "39KM/H")]
    assert disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_38],
        [p.speed_alt_b3_kmh for p in seq_38],
        b_candidates_list=[p.speed_b_candidates for p in seq_38],
    ) == [37.0, 38.0, 39.0]

    seq_33 = [parse_osd_text(t) for t in ("32KM/H", "3BKM/H", "34KM/H")]
    assert disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_33],
        [p.speed_alt_b3_kmh for p in seq_33],
        b_candidates_list=[p.speed_b_candidates for p in seq_33],
    ) == [32.0, 33.0, 34.0]

    # Case 4: Cruise fallback outside +/-12 km/h defaults to '8' >= 60 km/h and '3' <= 50 km/h
    seq_fb_hi = [parse_osd_text(t) for t in ("65KM/H", "B5KM/H", "66KM/H")]
    assert disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_fb_hi],
        [p.speed_alt_b3_kmh for p in seq_fb_hi],
    ) == [65.0, 85.0, 66.0]

    seq_fb_lo = [parse_osd_text(t) for t in ("15KM/H", "B1KM/H", "16KM/H")]
    assert disambiguate_b_speed_series(
        [p.speed_kmh for p in seq_fb_lo],
        [p.speed_alt_b3_kmh for p in seq_fb_lo],
    ) == [15.0, 31.0, 16.0]


def test_glued_tokens_and_gps_degree_prefix_recovery() -> None:
    """Glued dotless GPS/speed strings must not leak lon digits into speed, and washed prefixes must recover."""
    # Stationary clip where trailing fractional '4' of 77.334404 is glued directly to 0KM7H
    p_glued = parse_osd_text("N 28632566E77.3344040KM7H")
    assert p_glued.lat is not None and math.isclose(p_glued.lat, 28.632566, abs_tol=1e-7)
    assert p_glued.lon is not None and math.isclose(p_glued.lon, 77.334404, abs_tol=1e-7)
    assert p_glued.speed_kmh == 0.0

    p_glued2 = parse_osd_text("N 28.633862E7738742833KM/H")
    assert p_glued2.lat is not None and math.isclose(p_glued2.lat, 28.633862, abs_tol=1e-7)
    assert p_glued2.lon is not None and math.isclose(p_glued2.lon, 77.387428, abs_tol=1e-7)
    assert p_glued2.speed_kmh == 33.0

    # Washed-out degree prefixes (`N   632511`, `N2A632530`, orphan `632545 E 77.344681`) + <=3s gap interpolation
    samples = [
        parse_osd_text("N 28.632500 E 77.344600", is_gps_subcrop=True),
        parse_osd_text("N   632515 E 77 344625", is_gps_subcrop=True),
        parse_osd_text("N2A632530 E 77:344650", is_gps_subcrop=True),
        parse_osd_text("", is_gps_subcrop=True),  # 1-second full dropout -> interpolated
        parse_osd_text("632560 E 77/344700", is_gps_subcrop=True),
    ]
    ts = [0.0, 1.0, 2.0, 3.0, 4.0]
    lats, lons = _postprocess_clip_gps_series(
        ts,
        [s.lat for s in samples],
        [s.lon for s in samples],
        [s.lat_frac_only for s in samples],
        [s.lon_frac_only for s in samples],
    )
    expected_lats = [28.632500, 28.632515, 28.632530, 28.632545, 28.632560]
    expected_lons = [77.344600, 77.344625, 77.344650, 77.344675, 77.344700]
    for got_la, exp_la, got_lo, exp_lo in zip(lats, expected_lats, lons, expected_lons):
        assert got_la is not None and math.isclose(got_la, exp_la, abs_tol=1e-6)
        assert got_lo is not None and math.isclose(got_lo, exp_lo, abs_tol=1e-6)

    # Spike-only speed cleaner preserves real acceleration slope while rejecting single-frame glitch
    cleaned = smooth_speed_series([0.0, 1.0, 2.0, 3.0, 4.0], [35.0, 39.0, 145.0, 47.0, 51.0])
    assert cleaned[0] == 35.0 and cleaned[1] == 39.0 and cleaned[3] == 47.0 and cleaned[4] == 51.0
    assert cleaned[2] is not None and math.isclose(cleaned[2], 43.0, abs_tol=1.0)


def test_gps_sanitizer_repairs_068_prefix_and_55mps_velocity_glitches() -> None:
    """Repair 0.68xxxx majority glare rows in India and reject/interpolate >55 m/s 1-2 frame digit glitches."""
    ts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # Majority of clip has 0.6876xx (>50% washed out `28.`), plus a 1-frame >300 m/s digit flip at t=4.0 (`28.691500`)
    raw_lats = [0.687600, None, 0.687630, 28.687645, 28.691500, 28.687675, 0.687690]
    raw_lons = [77.537800, 77.537880, None, 77.538040, 77.538120, 77.538200, 77.538280]
    raw_txts = [
        "CP PLUS 2026/06/23 10:59:25 14o.687600 E77537800 25KM/H",
        "CP PLUS 2026/06/23 10:59:26 m o.687615 175537880 25KM/H",
        "CP PLUS 2026/06/23 10:59:27 12o. 687630 727.537960 25KM/H",
        "CP PLUS 2026/06/23 10:59:28 N 28.687645 E 77.538040 25KM/H",
        "CP PLUS 2026/06/23 10:59:29 N 28.691500 E 77.538120 25KM/H",
        "CP PLUS 2026/06/23 10:59:30 N 28.687675 E 77.538200 25KM/H",
        "CP PLUS 2026/06/23 10:59:31 no.687690 E 77.538280 25KM/H",
    ]
    speeds = [25.0] * 7
    c_lats, c_lons, n_pref, n_vel = sanitize_gps_series(
        timestamps_s=ts,
        lats=raw_lats,
        lons=raw_lons,
        speeds_kmh=speeds,
        raw_texts=raw_txts,
    )
    assert n_pref >= 4
    assert n_vel >= 1
    exp_lats = [28.687600, 28.687615, 28.687630, 28.687645, 28.687660, 28.687675, 28.687690]
    exp_lons = [77.537800, 77.537880, 77.537960, 77.538040, 77.538120, 77.538200, 77.538280]
    for la, ela, lo, elo in zip(c_lats, exp_lats, c_lons, exp_lons):
        assert la is not None and math.isclose(la, ela, abs_tol=1e-5)
        assert lo is not None and math.isclose(lo, elo, abs_tol=1e-5)
