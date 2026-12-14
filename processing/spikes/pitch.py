#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "scipy>=1.13", "opencv-python-headless>=4.10", "torch>=2.4"]
# ///
"""Phase 0 spike: where the pitch is, in metres.

Run after phase0.py and follow.py (cached cameras):

    uv run processing/spikes/pitch.py footage/rec3 <segment> [cx,cz,h,rot_deg,tilt_x,tilt_z,L,W,k]
    uv run processing/spikes/pitch.py footage/rec3 goals
    uv run processing/spikes/pitch.py footage/rec4 taps     (after tapping keypoints in pitchtap/server.py)
    uv run processing/spikes/pitch.py footage/rec4 review   (the fit, for checking in pitchtap/server.py)
    uv run processing/spikes/pitch.py footage/rec5 paint [start pose]  (choose the line colour, to confirm in pitchtap)
    uv run processing/spikes/pitch.py footage/rec3 fixture footage/bench/fixtures/pitch/<name>

The phones sit at (nearly) one point and the pitch is flat, so one 3x3
homography maps pitch coordinates (x along the touchline, z across, in
metres, origin at the centre spot) to viewing directions. It is fitted so
a standard pitch's lines land on the white lines in a clean background
panorama; length and width are free (they vary between pitches).

Writes <recording>/pitch/: background.jpg, lines.png, overlay.jpg and
pitch.json (the pose and dimensions). If detect.py has run, also places its
detections on the pitch: detect/detections_pitch.json (each with pitch
coordinates and whether it is on the pitch) and minimap.png (top-down).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recpaths  # noqa: E402
import follow  # noqa: E402
import phase0  # noqa: E402

DEG_PER_PX = 0.03            # background panorama resolution
YAW_RANGE = (-100.0, 100.0)  # degrees
PITCH_RANGE = (-2.0, 38.0)   # degrees below the horizon (down is +)
BG_FRAMES = 9                # median over this many frame pairs


class Pano:
    """Equirectangular panorama: pixel <-> (yaw, pitch) in degrees."""

    def __init__(self):
        self.w = int((YAW_RANGE[1] - YAW_RANGE[0]) / DEG_PER_PX)
        self.h = int((PITCH_RANGE[1] - PITCH_RANGE[0]) / DEG_PER_PX)

    def to_px(self, yaw, pitch):
        return (np.asarray(yaw) - YAW_RANGE[0]) / DEG_PER_PX, (np.asarray(pitch) - PITCH_RANGE[0]) / DEG_PER_PX

    def angles(self):
        yaw = np.radians(YAW_RANGE[0] + np.arange(self.w) * DEG_PER_PX)
        pitch = np.radians(PITCH_RANGE[0] + np.arange(self.h) * DEG_PER_PX)
        return np.meshgrid(yaw, pitch)


def background(rec: Path, seg: int, pano: Pano):
    """Median over frame pairs spread across the segment: players move,
    lines don't."""
    manifest = json.loads((rec / "manifest.json").read_text())
    report = json.loads((rec / "phase0" / "report.json").read_text())
    devs = phase0.paired_devices(manifest, report)
    flip = [report["upsideDown"]["main"], report["upsideDown"]["secondary"]]
    cm, cs = follow.setup_cameras(rec, report, devs, flip)
    cams = [cm.at(follow.SRC_W), cs.at(follow.SRC_W)]
    YY, PP = pano.angles()
    dirs = follow.direction(YY, PP)
    maps = []
    for c in cams:
        x, y, ok = c.project(dirs)
        d = np.minimum(np.minimum(x, c.w - 1 - x), np.minimum(y, c.h - 1 - y))
        maps.append((x, y, np.where(ok, d, -1)))
    # Each pixel from the phone that sees it farther from its frame edge.
    use_main = maps[0][2] >= maps[1][2]
    seen = (maps[0][2] >= 0) | (maps[1][2] >= 0)
    span = follow.calibrated_span(rec)
    if span:  # the mount moved during the game: the pitch is drawn from where the cameras were fitted
        starts = follow.segment_starts(devs)

        def room(k):
            d = min(devs["main"]["segments"][k]["durationMs"], devs["secondary"]["segments"][k]["durationMs"]) / 1000
            return min(d - 5, span[1] - starts[k] - 30) - max(5.0, span[0] - starts[k] + 30)

        if room(seg) < 20:
            was, seg = seg, max(phase0.covered_segments(manifest, report) or range(len(starts)), key=room)
            print(f"segment {was} is from before or after the mount was moved: the pitch is drawn from segment {seg}")
    o = report["segments"][seg]["offsetS"]
    dur = min(devs["main"]["segments"][seg]["durationMs"], devs["secondary"]["segments"][seg]["durationMs"]) / 1000
    lo, hi = 5.0, dur - 5
    if span:
        lo, hi = max(lo, span[0] - starts[seg] + 30), min(hi, span[1] - starts[seg] - 30)
    stack = []
    for a, b in phase0.grabs([lambda t=t: (
            phase0.frames_at(rec / devs["main"]["segments"][seg]["objectKey"], t, 1, 30, follow.SRC_W, flip[0])[0],
            phase0.frames_at(rec / devs["secondary"]["segments"][seg]["objectKey"], t + o, 1, 30, follow.SRC_W,
                             flip[1])[0]) for t in np.linspace(lo, hi, BG_FRAMES)]):
        wa = cv2.remap(a, maps[0][0], maps[0][1], cv2.INTER_LINEAR)
        wb = cv2.remap(b, maps[1][0], maps[1][1], cv2.INTER_LINEAR)
        stack.append(np.where(use_main[..., None], wa, wb))
    bg = np.median(np.stack(stack), axis=0).astype(np.uint8)
    bg[~seen] = 0
    return bg


def turf(bg: np.ndarray, hue_min: int = 30) -> np.ndarray:
    """The playing surface: the green region touching the bottom of the
    panorama, holes (lines, players) filled."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > hue_min) & (hsv[..., 0] < 95) & (hsv[..., 1] > 40)).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(green)
    keep = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    field = (lab == keep).astype(np.uint8)
    # Fill holes: anything not reachable from the top or sides through
    # non-field. Not the bottom: the near lines run off it.
    inv = (1 - field).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv)
    border = set(np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]))
    holes = np.isin(lab, [k for k in range(1, n) if k not in border])
    return (field.astype(bool) | holes)


def paint_colour(rec: Path, default: str = "white") -> str:
    """The pitch's marking colour from <recording>/pitch/paint.json
    ({"paint": "yellow"}; multi-sport turf often marks football in a colour),
    or written by a normal run asked to choose ("auto").
    `default` without the file. "auto" (in the file) has a normal run
    choose the colour itself (choose_paint, advisory: check its choice)."""
    path = rec / "pitch" / "paint.json"
    return json.loads(path.read_text())["paint"] if path.exists() else default


# Coloured paint: (top-hat size px, colour threshold), smallest first. The colour
# is measured against the turf around each pixel at that scale, along the
# paint's direction in Lab's a*b* plane (PAINTS). Thin far lines only stand out
# at small sizes and must also be more saturated than their surroundings there
# (broad haze patches on a floodlit far half are as yellow as faint paint);
# near lines are wide and contrasty, so the large sizes take only a high
# threshold and no saturation test (the yellow stripe of a red/yellow
# touchline is less saturated than the red beside it). Tuned on yellow.
COLOUR_SCALES = ((5, 3), (9, 3), (21, 7), (61, 12), (151, 14))
COLOUR_SAT_MAX_K = 21

# Paint colours the line finder knows: Lab a*b* direction (degrees from +a*,
# red, towards +b*, yellow) and OpenCV hue windows (0-180). White is found
# by brightness instead (line_mask). Only white and yellow have been checked
# on real fields; the others are set from the colour wheel.
PAINTS = {
    "yellow": (90.0, ((12, 40),)),
    "orange": (60.0, ((5, 20),)),
    "red": (30.0, ((0, 8), (165, 180))),
    "blue": (-90.0, ((90, 130),)),
}


def colour_mask(bg: np.ndarray, paint: str) -> np.ndarray:
    """Paint of a colour in PAINTS on the turf. Faint far markings (the
    2026-10-28 game's yellow centre circle and far ends) differ from the haze
    around them by 1-3 units of colour, so they are not found; the mask keeps
    what is unambiguous and leaves the far end to tapped keypoints."""
    angle, hues = PAINTS[paint]
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    th = np.radians(angle)
    # Yellow is exactly b* (angle 90): the same mask as when this was yellow only.
    c = (lab[..., 1] - 128) * np.float32(round(np.cos(th), 12)) + (lab[..., 2] - 128) * np.float32(round(np.sin(th), 12))
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)

    def tophat(ch, k):
        return cv2.morphologyEx(ch, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    raw = np.zeros(c.shape, bool)
    for k, t in COLOUR_SCALES:
        raw |= (tophat(c, k) > t) & ((tophat(sat, k) > 2 * t) if k <= COLOUR_SAT_MAX_K else True)
    tf = turf(bg, hue_min=20)
    field = cv2.dilate(tf.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    # The turf's far edge against a dark backdrop reads as a coloured band.
    inner = np.arange(bg.shape[0])[:, None] > np.argmax(tf, axis=0)[None, :] + 8
    h = hsv[..., 0]
    in_hue = np.zeros(h.shape, bool)
    for lo, hi in hues:
        in_hue |= (h >= lo) & (h < hi)
    raw &= in_hue & field & inner
    # Keep line-shaped pieces: drops leaves, kit bags and floodlight glare.
    n, lab_, st, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 15:
            continue
        x0, y0, w0, h0 = st[i, :4]
        ys, xs = np.nonzero(lab_[y0:y0 + h0, x0:x0 + w0] == i)
        _, (w, hh), _ = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
        length = max(w, hh)
        keep[i] = length > 25 and st[i, cv2.CC_STAT_AREA] / length < 0.12 * length
    return (keep[lab_] * 255).astype(np.uint8)


def line_mask(bg: np.ndarray, paint: str = "white") -> np.ndarray:
    """Pitch markings on the turf, in the pitch's paint colour (see
    paint_colour; colour_mask for the colours in PAINTS).

    White paint: brighter than its surroundings at some
    scale (lines are a few pixels wide far away, tens nearby) and
    unsaturated (the blue, yellow and red markings belong to other sports).
    "Unsaturated" is S < 100, not lower: a line one or two pixels wide at
    the far end blends with the grass around it, so its pixels stay fairly
    saturated (the 2026-10-21 field's end markings were lost at S < 60). The
    turf's hue bound is lower than turf()'s default because one phone's
    colour cast can put distant grass at hue ~25-30 (that field's Main half)."""
    if paint in PAINTS:
        return colour_mask(bg, paint)
    if paint != "white":
        raise ValueError(f"unknown paint colour {paint!r} (white or one of {', '.join(PAINTS)})")
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    tophat = np.zeros_like(v)
    for k in (15, 41, 101):
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        tophat = np.maximum(tophat, cv2.morphologyEx(v, cv2.MORPH_TOPHAT, se))
    white = (tophat > 25) & (hsv[..., 1] < 100) & (v > 120)
    field = cv2.dilate(turf(bg, hue_min=20).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return ((white & field) * 255).astype(np.uint8)


CIRCLE_R = 9.15
PEN_DEPTH, PEN_HALF = 16.5, 20.16
GOAL_DEPTH, GOAL_HALF = 5.5, 9.16
PEN_SPOT = 11.0


NOMINAL = (100.0, 64.0)  # sets how many points each line gets


def _elements(L: float, W: float, k: float = 1.0):
    """A pitch's markings: ("seg", a, b) or ("arc", centre, r, t0, t1). `k`
    scales the fixed-size ones (centre circle, areas, penalty spot): small
    pitches often shrink them."""
    hl, hw = L / 2, W / 2
    CIRCLE_R_, PEN_DEPTH_, PEN_HALF_ = k * CIRCLE_R, k * PEN_DEPTH, k * PEN_HALF
    GOAL_DEPTH_, GOAL_HALF_, PEN_SPOT_ = k * GOAL_DEPTH, k * GOAL_HALF, k * PEN_SPOT
    els = [("seg", (-hl, -hw), (hl, -hw)), ("seg", (-hl, hw), (hl, hw)),     # touchlines
           ("seg", (-hl, -hw), (-hl, hw)), ("seg", (hl, -hw), (hl, hw)),     # goal lines
           ("seg", (0, -hw), (0, hw)),                                       # halfway line
           ("arc", (0, 0), CIRCLE_R_, 0.0, 2 * np.pi)]                       # centre circle
    # Penalty arc: the part of the circle round the spot outside the area.
    t = np.arccos((PEN_DEPTH - PEN_SPOT) / CIRCLE_R)
    for sgn in (-1, 1):
        x0 = sgn * hl
        for depth, half in ((PEN_DEPTH_, PEN_HALF_), (GOAL_DEPTH_, GOAL_HALF_)):
            xi = x0 - sgn * depth
            els += [("seg", (xi, -half), (xi, half)), ("seg", (x0, -half), (xi, -half)),
                    ("seg", (x0, half), (xi, half))]
        spot = (x0 - sgn * PEN_SPOT_, 0)
        els.append(("arc", spot, CIRCLE_R_, -t, t) if sgn < 0 else ("arc", spot, CIRCLE_R_, np.pi - t, np.pi + t))
    return els


NEAR_TOUCHLINE, HALFWAY, CENTRE_CIRCLE = 0, 4, 5  # indices into _elements


def pitch_lines(L: float, W: float, k: float = 1.0, step: float = 0.5, only=None) -> np.ndarray:
    """Points (x, z) in metres along a standard pitch's lines: x along the
    touchlines, z across (away from the camera), origin at the centre spot.
    Each marking gets the same number of points whatever L and W are (set
    from NOMINAL), so a fit always sees the same residuals."""
    pts = []
    for i, (e, en) in enumerate(zip(_elements(L, W, k), _elements(*NOMINAL))):
        if only is not None and i not in only:
            continue
        if e[0] == "seg":
            n = max(2, int(np.hypot(en[2][0] - en[1][0], en[2][1] - en[1][1]) / step))
            pts.append(np.linspace(e[1], e[2], n))
        else:
            _, (cx, cz), r, t0, t1 = e
            n = max(8, int(en[2] * (en[4] - en[3]) / step))
            t = np.linspace(t0, t1, n)
            pts.append(np.c_[cx + r * np.cos(t), cz + r * np.sin(t)])
    return np.concatenate(pts)


class PitchPose:
    """Pitch coordinates <-> viewing directions.

    The camera stands at (cx, cz) on the pitch, h metres up. The pitch is
    turned by `rot` about the vertical, and the ground tilted by `tilt_x`,
    `tilt_z` (radians) relative to the panorama's level.
    `k` scales the fixed-size markings (see _elements). `warp` (degrees) adds
    w1 * u + w2 * u**2 + w3 * q**2 to every vertical angle, u = yaw / 60
    degrees, q = the angle below the horizon / 30 degrees: a smooth
    correction for what one flat pitch and the camera model can't explain
    (calibration error toward a frame's edge, a crowned or tilted pitch).
    w3 is for the bottom of the frames: the stitcher can't separate both
    phones' focal lengths from the angle between them, and a focal a few
    percent off bends the near touchline (rec7: ~1 deg at 35 deg down).
    Parameters: [cx, cz, h, rot, tilt_x, tilt_z, L, W, k(, w1, w2(, w3))].
    """

    def __init__(self, v):
        self.cx, self.cz, self.h, self.rot, self.tx, self.tz, self.L, self.W, self.k = v[:9]
        self.w1, self.w2 = (v[9], v[10]) if len(v) > 9 else (0.0, 0.0)
        self.w3 = v[11] if len(v) > 11 else 0.0
        cx_, sx = np.cos(self.tx), np.sin(self.tx)
        cz_, sz = np.cos(self.tz), np.sin(self.tz)
        rx = np.array([[1, 0, 0], [0, cx_, -sx], [0, sx, cx_]])
        rz = np.array([[cz_, -sz, 0], [sz, cz_, 0], [0, 0, 1]])
        self.Rt = rx @ rz

    def directions(self, xz: np.ndarray) -> np.ndarray:
        X, Z = xz[:, 0] - self.cx, xz[:, 1] - self.cz
        c, s = np.cos(self.rot), np.sin(self.rot)
        q = np.stack([c * X - s * Z, np.full_like(X, self.h), s * X + c * Z], -1)
        return q @ self.Rt.T

    def directions3(self, xz: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Like directions, for points `height` metres above the ground."""
        X, Z = xz[:, 0] - self.cx, xz[:, 1] - self.cz
        c, s = np.cos(self.rot), np.sin(self.rot)
        q = np.stack([c * X - s * Z, self.h - np.asarray(height, float), s * X + c * Z], -1)
        return q @ self.Rt.T

    def vector(self) -> np.ndarray:
        return np.array([self.cx, self.cz, self.h, self.rot, self.tx, self.tz, self.L, self.W, self.k,
                         self.w1, self.w2, self.w3], float)

    def warp_json(self) -> list[float]:
        return [self.w1, self.w2, self.w3]

    def warp(self, yaw_deg, pitch_deg=0.0):
        """Degrees added to the true vertical angle at (yaw, pitch)."""
        u = np.asarray(yaw_deg) / 60.0
        q = np.asarray(pitch_deg) / 30.0
        return self.w1 * u + self.w2 * u * u + self.w3 * q * q

    def unwarp(self, yaw_deg, pitch_deg):
        """The true vertical angle (degrees) of a panorama direction: inverts
        p_pano = p + warp(yaw, p), a quadratic in p once w3 is set."""
        yaw_deg, pitch_deg = np.asarray(yaw_deg, float), np.asarray(pitch_deg, float)
        c = pitch_deg - self.warp(yaw_deg)  # p + a * p**2 = c
        a = self.w3 / 900.0
        if abs(a) < 1e-12:
            return c
        disc = np.maximum(1.0 + 4.0 * a * c, 0.0)
        return 2.0 * c / (1.0 + np.sqrt(disc))  # the root near c, stable for small a

    def _to_angles(self, d):
        yaw = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        pitch = np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))
        return np.c_[yaw, pitch + self.warp(yaw, pitch)]

    def angles3(self, xz: np.ndarray, height: np.ndarray) -> np.ndarray:
        return self._to_angles(self.directions3(xz, height))

    def angles(self, xz: np.ndarray) -> np.ndarray:
        return self._to_angles(self.directions(xz))

    def ground_track(self, yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, float]:
        """One ray's course over the ground: its unit direction in pitch
        metres and the metres it drops per metre along that course
        (negative: it climbs). A point r metres along is
        (cx, cz) + r x direction, h - r x drop above the ground."""
        y, p = np.radians(yaw_deg), np.radians(self.unwarp(yaw_deg, pitch_deg))
        d = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]) @ self.Rt
        c, s = np.cos(self.rot), np.sin(self.rot)
        u = np.array([c * d[0] + s * d[2], -s * d[0] + c * d[2]])
        n = max(float(np.hypot(*u)), 1e-9)
        return u / n, float(d[1] / n)

    def to_pitch(self, yaw_deg, pitch_deg) -> np.ndarray:
        """Where rays (degrees) meet the ground, in pitch metres; NaN above
        the horizon."""
        y, p = np.radians(yaw_deg), np.radians(self.unwarp(yaw_deg, pitch_deg))
        d = np.stack([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)], -1) @ self.Rt
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(d[..., 1] > 1e-6, self.h / d[..., 1], np.nan)
        X0, Z0 = d[..., 0] * k, d[..., 2] * k
        c, s = np.cos(self.rot), np.sin(self.rot)
        return np.stack([c * X0 + s * Z0 + self.cx, -s * X0 + c * Z0 + self.cz], -1)


# Fit stages: (markings used or None for all, distance truncation px,
# indices of PitchPose parameters left free). Scale is fixed by the
# markings' size (k): one view can't tell a big pitch seen from high up from
# a small one seen from low down.
STAGES = [
    ((NEAR_TOUCHLINE, HALFWAY, CENTRE_CIRCLE), 120, (0, 1, 2, 3, 4, 5, 7)),
    ((NEAR_TOUCHLINE, HALFWAY, CENTRE_CIRCLE), 40, (0, 1, 2, 3, 4, 5, 7)),
    (None, 40, (0, 1, 2, 3, 4, 5, 6, 7)),
    # w3 (11) stays out: on lines alone it trades with the camera height
    # and the pitch's size (rec7 ran to 136 m long); taps pin it down.
    (None, 12, (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)),
    (None, 6, (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)),
]
X_SCALE = np.array([1, 1, 0.1, 0.02, 0.01, 0.01, 1, 1, 0.05, 0.05, 0.05, 0.05])


def fit_pose(mask: np.ndarray, pano: Pano, v0, stages=STAGES, verbose: bool = True):
    """Least squares on the distance from the model's line points to the
    nearest painted pixel, truncated and blurred, coarse to fine, starting
    from the clearest markings so the fit can't lock onto the wrong line."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    v = PitchPose(v0).vector()  # poses without w1-w3 get them as 0
    for only, trunc, free in stages:
        free = list(free)
        dt = cv2.GaussianBlur(np.minimum(dist, trunc), (0, 0), max(1.0, trunc / 6))

        def resid(sub, v=v, free=free):
            p = v.copy()
            p[free] = sub
            pose = PitchPose(p)
            ang = pose.angles(pitch_lines(pose.L, pose.W, pose.k, only=only))
            x, y = pano.to_px(ang[:, 0], ang[:, 1])
            ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
            r = np.zeros(len(x))
            r[ok] = map_coordinates(dt, [y[ok], x[ok]], order=1)
            return r / trunc

        sol = least_squares(resid, v[free], loss="soft_l1", f_scale=0.3, x_scale=X_SCALE[free], diff_step=1e-3)
        v[free] = sol.x
        if not verbose:
            continue
        print(f"  {'all markings' if only is None else 'near/halfway/circle'}, trunc {trunc:3d}px: camera at "
              f"({v[0]:.1f}, {v[1]:.1f}) m, {v[2]:.2f} m up, rot {np.degrees(v[3]):.1f} deg, pitch "
              f"{v[6]:.1f} x {v[7]:.1f} m, mean dist {trunc * np.abs(sol.fun).mean():.1f}px")
    return PitchPose(v)


def draw(bg: np.ndarray, pano: Pano, pose: PitchPose, only=None) -> np.ndarray:
    img = bg.copy()
    ang = pose.angles(pitch_lines(pose.L, pose.W, pose.k, step=0.1, only=only))
    x, y = pano.to_px(ang[:, 0], ang[:, 1])
    ok = (x >= 0) & (x < pano.w) & (y >= 0) & (y < pano.h)
    for xi, yi in zip(x[ok].astype(int), y[ok].astype(int)):
        cv2.circle(img, (xi, yi), 2, (0, 0, 255), -1)
    return img


def load_pose(rec: Path) -> PitchPose:
    j = json.loads((rec / "pitch" / "pitch.json").read_text())
    return PitchPose([*j["cameraXZ"], j["heightM"], j["rotRad"], *j["tiltRad"], j["lengthM"], j["widthM"],
                      j["markingScale"], *j.get("warpDeg", [0.0, 0.0])])


ON_PITCH_MARGIN = 1.0  # metres outside the lines that still count (players on the line, referees)


def place_detections(rec: Path, pose: PitchPose) -> None:
    """Pitch coordinates for detect.py's detections, an on-pitch flag, and a
    top-down map: people on the pitch coloured by time, people off it in
    grey, ball candidates on it as red dots."""
    path = recpaths.cache(rec) / "detect" / "detections.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    hl, hw = pose.L / 2 + ON_PITCH_MARGIN, pose.W / 2 + ON_PITCH_MARGIN
    for f in data["frames"]:
        for d in f["detections"]:
            x, z = pose.to_pitch(d["yaw"], d["pitch"])
            d["xz"] = None if np.isnan(x) else [round(float(x), 2), round(float(z), 2)]
            d["onPitch"] = bool(d["xz"] is not None and abs(x) <= hl and abs(z) <= hw)
    (recpaths.cache(rec) / "detect" / "detections_pitch.json").write_text(json.dumps(data))

    s, pad = 8, 40  # px per metre, border
    W_, H_ = int(pose.L * s) + 2 * pad, int(pose.W * s) + 2 * pad

    def px(x, z):  # far touchline at the top
        return int(pad + (x + pose.L / 2) * s), int(pad + (pose.W / 2 - z) * s)

    img = np.full((H_, W_, 3), (60, 120, 60), np.uint8)
    ln = pitch_lines(pose.L, pose.W, pose.k, step=0.1)
    for x, z in ln:
        cv2.circle(img, px(x, z), 1, (255, 255, 255), -1)
    n = len(data["frames"])
    on_counts = []
    for i, f in enumerate(data["frames"]):
        hue = int(150 * i / max(1, n - 1))
        col = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        on = 0
        for d in f["detections"]:
            if d["xz"] is None:
                continue
            x, z = d["xz"]
            if not (-pose.L / 2 - 15 < x < pose.L / 2 + 15 and -pose.W / 2 - 15 < z < pose.W / 2 + 15):
                continue
            if d["cls"] == "person":
                on += d["onPitch"]
                cv2.circle(img, px(x, z), 2, col if d["onPitch"] else (150, 150, 150), -1)
            elif d["onPitch"]:
                cv2.circle(img, px(x, z), 2, (0, 0, 255), -1)
        on_counts.append(on)
    cv2.imwrite(str(rec / "pitch" / "minimap.png"), img)
    print(f"people on the pitch per frame: median {int(np.median(on_counts))}"
          f" (range {min(on_counts)}-{max(on_counts)}); all people {int(np.median([sum(d['cls'] == 'person' for d in f['detections']) for f in data['frames']]))}")


GOAL_W, GOAL_H = 7.32, 2.44   # full-size goal
GOAL_WIDTHS = (5.5, 7.6)      # searched: small-sided to full-size
END_SHIFT_M = (15.0, 6.0)     # an end's markings may sit this far off the whole-pitch fit (x, z)
GOAL_LINE_PX = 8.0            # a goal's base is within this many panorama pixels of its goal line
GOAL_CENTRE_FRAC = 0.15        # ... and its centre within this fraction of the 6-yard box's half-width
                               # of the boxes' centre (both scale-free: at a grazing angle metres along
                               # the ground are only pixels, and one end alone can't pin down scale)
GOAL_MAX_DIST_PX = 3.0        # mean distance from the frame to white structure, at most


def white_structures(bg: np.ndarray) -> np.ndarray:
    """Thin bright unsaturated things anywhere (posts, crossbars, nets,
    lines): not limited to the turf, since goals stand above it."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    tophat = np.maximum(cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((1, 15), np.uint8)),
                        cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((15, 1), np.uint8)))
    return (((tophat > 30) & (hsv[..., 1] < 70) & (v > 130)) * 255).astype(np.uint8)


def end_markings(side: int, L: float, k: float, step: float = 0.25) -> np.ndarray:
    """One end's goal line (between the 18-yard box's sides), 6- and 18-yard
    boxes and penalty arc, as pitch points."""
    from scipy.ndimage import map_coordinates  # noqa: F401  (keeps imports local to the goal code)

    x0 = side * L / 2
    pts = []
    half = k * PEN_HALF
    pts.append(np.c_[np.full(80, x0), np.linspace(-half, half, 80)])
    for depth, h_ in ((k * PEN_DEPTH, k * PEN_HALF), (k * GOAL_DEPTH, k * GOAL_HALF)):
        xi = x0 - side * depth
        n = int(2 * h_ / step)
        pts.append(np.c_[np.full(n, xi), np.linspace(-h_, h_, n)])
        m = int(depth / step)
        for zz in (-h_, h_):
            pts.append(np.c_[np.linspace(x0, xi, m), np.full(m, zz)])
    t = np.arccos((PEN_DEPTH - PEN_SPOT) / CIRCLE_R)
    a = np.linspace(-t, t, 40) + (np.pi if side > 0 else 0.0)
    spot = x0 - side * k * PEN_SPOT
    pts.append(np.c_[spot + k * CIRCLE_R * np.cos(a), k * CIRCLE_R * np.sin(a)])
    return np.concatenate(pts)


def goal_frame(x0: float, z0: float, w: float, h: float, step: float = 0.1):
    """Posts and crossbar of a goal on the goal line x0 centred at z0:
    (pitch xz, height) samples."""
    ph = np.arange(0.2, h + 1e-6, step)  # posts, from just above the ground
    cz = np.arange(-w / 2, w / 2 + 1e-6, step)
    xz = np.r_[np.c_[np.full(len(ph), x0), np.full(len(ph), z0 - w / 2)],
               np.c_[np.full(len(ph), x0), np.full(len(ph), z0 + w / 2)],
               np.c_[np.full(len(cz), x0), z0 + cz]]
    height = np.r_[ph, ph, np.full(len(cz), h)]
    return xz, height


# A frame is scored on the part of it the panorama shows. From a low mount a far goal's crossbar is
# above the top edge (rec8: both, ~30% of each frame in view, the lower posts); counted as far from
# white, the missing part let a smaller frame wholly in view win (5.5 and 5.8 m for two 7.32 m goals).
GOAL_MIN_IN_VIEW = 0.25  # of the frame, and of each post: with less in view a frame isn't scored


def frame_fit(goal_dt: np.ndarray, pano: Pano, pose: PitchPose, x0: float, z0: float, w: float, h: float,
              step: float = 0.2, trunc: float = 8.0) -> tuple[float, float]:
    """(mean px from white structure, share in view) of a goal frame's
    points, over those inside the panorama only. inf when too little is in
    view to say (GOAL_MIN_IN_VIEW): both posts must show, or a frame with
    one post on white and the rest out of sight would score a perfect 0 on
    fewer points than the true frame is scored on. With the crossbar out of
    view the posts alone place the goal; its height is then not measured."""
    from scipy.ndimage import map_coordinates

    xz, height = goal_frame(x0, z0, w, h, step=step)
    ang = pose.angles3(xz, height)
    x, y = pano.to_px(ang[:, 0], ang[:, 1])
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    share = float(ok.mean())
    n = len(np.arange(0.2, h + 1e-6, step))  # points per post: see goal_frame
    if min(share, ok[:n].mean(), ok[n:2 * n].mean()) < GOAL_MIN_IN_VIEW:
        return float("inf"), share
    return float(np.minimum(map_coordinates(goal_dt, [y[ok], x[ok]], order=1), trunc).mean()), share


END_TOUCHLINE_M = 35.0  # an end's local fit also uses this much of each touchline


def end_points(side: int, L: float, W: float, k: float) -> np.ndarray:
    """An end's markings plus the nearby stretch of both touchlines."""
    x0 = side * L / 2
    xs = np.linspace(x0, x0 - side * END_TOUCHLINE_M, 120)
    return np.concatenate([end_markings(side, L, k), np.c_[xs, np.full(120, -W / 2)], np.c_[xs, np.full(120, W / 2)]])


def fit_end_pose(line_dt: np.ndarray, pano: Pano, pose: PitchPose, side: int) -> tuple[PitchPose, float]:
    """The pitch pose refitted on one end's markings only. The whole-pitch
    fit can be metres off at a far end (a fraction of a degree near the
    horizon is a long way on the ground); locally the paint pins it down."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    v = pose.vector()
    free = [0, 1, 2, 3, 4, 5, 6]
    for trunc in (60, 25, 10):
        dt = cv2.GaussianBlur(np.minimum(line_dt, trunc), (0, 0), max(1.0, trunc / 6))

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            q = PitchPose(p)
            ang = q.angles(end_points(side, q.L, q.W, q.k))
            x, y = pano.to_px(ang[:, 0], ang[:, 1])
            ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
            r = np.ones(len(x))
            r[ok] = map_coordinates(dt, [y[ok], x[ok]], order=1) / trunc
            return r

        sol = least_squares(resid, v[free], loss="soft_l1", f_scale=0.3, x_scale=X_SCALE[free], diff_step=1e-3)
        v[free] = sol.x
    return PitchPose(v), float(np.median(resid(v[free])) * 10)


GOAL_SEARCH_M = ((-15.0, 20.0), 15.0)  # candidates: along the pitch (inwards, outwards) and across
GOAL_CANDIDATES = 3                     # best distinct candidates kept per end
END_LINES_MAX_PX = 3.0                  # after the refit, an end's markings sit this close to the paint


def goal_candidates(goal_dt: np.ndarray, pano: Pano, pose: PitchPose, side: int) -> list[tuple]:
    """Goal-shaped white structures near one end: (mean distance px, x, z,
    width, height) in `pose`'s coordinates, best first, at least 4 m apart.
    Includes stored goals and other pitches' goals: the markings decide."""
    def score(x0, z0, w):
        return min(frame_fit(goal_dt, pano, pose, x0, z0, w, GOAL_H * min(1.0, w / GOAL_W))[0], 99.0)

    hl = pose.L / 2
    found = []
    for dx in np.arange(GOAL_SEARCH_M[0][0], GOAL_SEARCH_M[0][1] + 1e-6, 0.5):
        for z0 in np.arange(-GOAL_SEARCH_M[1], GOAL_SEARCH_M[1] + 1e-6, 0.5):
            for w in np.arange(*GOAL_WIDTHS, 0.4):
                found.append((score(side * (hl + dx), z0, w), side * (hl + dx), z0, w))
    found.sort()
    kept = []
    for m, x0, z0, w in found:
        if all(np.hypot(x0 - k[1], z0 - k[2]) >= 4 for k in kept):
            # Polish around it.
            best = (m, x0, z0, w)
            for ox in np.arange(-0.5, 0.51, 0.1):
                for oz in np.arange(-0.5, 0.51, 0.1):
                    for ow in np.arange(-0.3, 0.31, 0.1):
                        m2 = score(x0 + ox, z0 + oz, w + ow)
                        if m2 < best[0]:
                            best = (m2, x0 + ox, z0 + oz, w + ow)
            kept.append((*best, GOAL_H * min(1.0, best[3] / GOAL_W)))
        if len(kept) == GOAL_CANDIDATES:
            break
    return kept


def detect_goals(bg: np.ndarray, mask: np.ndarray, pano: Pano, pose: PitchPose):
    """The two on-pitch goals and a pitch pose corrected with them. Goal-
    shaped white structures near each end are candidates; every left/right
    pair is tried by refitting the pitch so the two goals stand mid goal
    line and the paint still fits. The right pair leaves each end's goal
    line, 6- and 18-yard boxes on the paint with the goals centred on them;
    a stored goal or another pitch's can't. Frames are scored on the part
    of them in view (frame_fit; "inViewShare" in each goal). Run once per
    game. Returns (goals, pose)."""
    from scipy.ndimage import map_coordinates

    line_dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    goal_dt = cv2.distanceTransform((white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)

    def mean_dist(dt, ang, trunc=12):
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
        d = np.full(len(x), float(trunc))
        d[ok] = np.minimum(map_coordinates(dt, [y[ok], x[ok]], order=1), trunc)
        return float(d.mean())

    cands = {side: goal_candidates(goal_dt, pano, pose, side) for side in (-1, 1)}
    for side in (-1, 1):
        print(f"{'left' if side < 0 else 'right'} candidates:",
              [(round(c[0], 1), round(c[1], 1), round(c[2], 1), round(c[3], 2)) for c in cands[side]])
    trials = []
    for cl in cands[-1]:
        for cr in cands[1]:
            sizes = {-1: (cl[3], cl[4]), 1: (cr[3], cr[4])}
            q = refit_with_goals(mask, bg, pano, pose, sizes)
            ends = {side: mean_dist(line_dt, q.angles(end_markings(side, q.L, q.k))) for side in (-1, 1)}
            fits = {side: frame_fit(goal_dt, pano, q, side * q.L / 2, 0.0, *sizes[side], step=0.1) for side in (-1, 1)}
            frames = {side: min(fits[side][0], 8.0) for side in (-1, 1)}
            shares = {side: fits[side][1] for side in (-1, 1)}
            trials.append((sum(ends.values()) + sum(frames.values()), q, sizes, ends, frames, shares))
            print(f"  pair {cl[1]:.0f}/{cl[2]:.0f} + {cr[1]:.0f}/{cr[2]:.0f}: ends' lines {ends[-1]:.1f}/{ends[1]:.1f} px,"
                  f" goals {frames[-1]:.1f}/{frames[1]:.1f} px; pitch {q.L:.1f} x {q.W:.1f}, camera {q.h:.2f} m")
    _, q, sizes, ends, frames, shares = min(trials, key=lambda t: t[0])
    goals = []
    for side in (-1, 1):
        valid = ends[side] <= END_LINES_MAX_PX and frames[side] <= GOAL_MAX_DIST_PX
        goals.append({"side": side, "x": round(side * q.L / 2, 2), "z": 0.0, "width": round(sizes[side][0], 2),
                      "height": round(sizes[side][1], 2), "valid": bool(valid),
                      "endLinesPx": round(ends[side], 2), "frameToWhitePx": round(frames[side], 2),
                      "inViewShare": round(shares[side], 2)})
    return goals, q


def goals_in(goals: list[dict], found: PitchPose, pose: PitchPose) -> list[dict]:
    """Goals found under the pose `found`, in `pose`'s pitch metres: each
    stays where it was seen in the panorama (through its post bases).
    detect_goals returns goals in its own corrected pose; when that pose
    isn't kept (a goal was rejected), the goals must follow the pose that
    is, or they are drawn metres off its goal lines (rec7 in the app: goals
    at +-64 m from a discarded 128 m trial, on a 107 m pitch)."""
    out = []
    for g in goals:
        bases = np.array([[g["x"], g["z"] - g["width"] / 2], [g["x"], g["z"] + g["width"] / 2]])
        a = found.angles(bases)
        nb = pose.to_pitch(a[:, 0], a[:, 1])
        if np.isnan(nb).any():
            out.append(dict(g))
            continue
        w = float(np.hypot(*(nb[1] - nb[0])))
        out.append({**g, "x": round(float(nb[:, 0].mean()), 2), "z": round(float(nb[:, 1].mean()), 2),
                    "width": round(w, 2), "height": round(g["height"] * w / g["width"], 2)})
    return out


TAPPED_GOAL_WIDTHS = (3.0, 7.6)  # searched from a tapped post: 9-a-side goals up to full-size
TAPPED_GOAL_Z_M = 3.0            # with no post tapped, a goal's centre is within this of the goal line's middle
POST_TAP_M = 0.3                 # a tapped post base may be this far along the goal line from the post
# Goal widths as made (12, 16, 18, 21 and 24 ft). Seen from a touchline a goal's width is a few pixels
# per 0.3 m (rec7: the frame fits within 0.5 px from 7.1 to 7.7 m), so a standard width this close to
# the best fit is taken instead of it.
STANDARD_GOAL_WIDTHS = (3.66, 4.88, 5.49, 6.40, 7.32)
STANDARD_GOAL_PX = 0.5
# A crossbar is looked for up to this far above its standard height: 2.44 m is the height under the bar
# (its centre is 0.06 m higher), and at a far end the map's heights are a few percent out. Without it a
# smaller frame with its bar on the net or a back stay can score better than the true one, whose bar
# the model draws just under the real one (rec6's left goal: 6.1 x 2.03 m at 1.7 px, valid, against
# 7.32 m at 2.2 px; with the bar 0.2 m higher the 7.32 m frame is 0.1 px from white, as on every recording).
CROSSBAR_SLACK_M = (0.0, 0.1, 0.2)
POST_TAP = "{e} near post base"  # pitchtap/server.py's name for a goal's tapped post


def post_on_goal_line(pose: PitchPose, pano: Pano, side: int, tap: dict, step: float = 0.02) -> float:
    """Where along its goal line (z, metres) a tapped post base stands: the
    point of the pose's goal line nearest the tap in the panorama. Not where
    the tap's ray meets the ground: at a grazing angle that runs metres
    along the line for a few pixels off it (rec8's left post: a tap 4 px
    from the line landed 1.1 m along it)."""
    zz = np.arange(-pose.W / 2, pose.W / 2 + 1e-6, step)
    a = pose.angles(np.c_[np.full_like(zz, side * pose.L / 2), zz])
    x, y = pano.to_px(a[:, 0], a[:, 1])
    tx, ty = pano.to_px(tap["yaw"], tap["pitch"])
    return float(zz[np.argmin(np.hypot(x - tx, y - ty))])


def goals_on_lines(bg: np.ndarray, mask: np.ndarray, pano: Pano, pose: PitchPose, taps: dict) -> list[dict]:
    """The goals of a pitch whose pose is settled (fitted with tapped
    keypoints): each stands on its goal line, and the pose isn't refitted.
    A tapped near post base fixes that post (post_on_goal_line), and the
    width is the one whose frame lies best on white structure (frame_fit:
    the part in view; the crossbar up to CROSSBAR_SLACK_M higher); without a tap the goal's centre is searched too. A
    tapped post whose frame can't be found (a dark or cluttered end) still
    gives the goal: centred on the pitch, as goals are.
    "from" says which: "tap+frame", "frame" or "tap". "inViewShare" is how
    much of the frame the panorama shows: where the crossbar is cut off the
    height is the standard one for the width, not measured."""
    from scipy.ndimage import map_coordinates

    line_dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    goal_dt = cv2.distanceTransform((white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)

    def dist(dt, ang, trunc):
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
        d = np.full(len(x), float(trunc))
        d[ok] = np.minimum(map_coordinates(dt, [y[ok], x[ok]], order=1), trunc)
        return float(d.mean())

    def height(w):
        return GOAL_H * min(1.0, w / GOAL_W)

    goals = []
    for side, e in ((-1, "left"), (1, "right")):
        x0 = side * pose.L / 2

        def frame(z0, w):
            return min(frame_fit(goal_dt, pano, pose, x0, z0, w, height(w) + dh)[0] for dh in CROSSBAR_SLACK_M)

        tap = taps.get(POST_TAP.format(e=e))
        zp = post_on_goal_line(pose, pano, side, tap) if tap and not tap.get("skipped") else None
        if zp is not None:
            # The near post is the one at smaller z; the goal opens away from the camera.
            posts = zp + np.arange(-POST_TAP_M, POST_TAP_M + 1e-6, 0.1)
            widths = np.arange(TAPPED_GOAL_WIDTHS[0], TAPPED_GOAL_WIDTHS[1] + 1e-6, 0.1)
            centres = lambda w: posts + w / 2  # noqa: E731
        else:
            widths = np.arange(GOAL_WIDTHS[0], GOAL_WIDTHS[1] + 1e-6, 0.1)
            centres = lambda w: np.arange(-TAPPED_GOAL_Z_M, TAPPED_GOAL_Z_M + 1e-6, 0.1)  # noqa: E731
        d, z0, w = min((frame(c, w), c, w) for w in widths for c in centres(w))
        std = min((frame(c, w), c, w) for w in STANDARD_GOAL_WIDTHS if widths[0] - 0.05 <= w <= widths[-1] + 0.05
                  for c in centres(w))
        if std[0] <= d + STANDARD_GOAL_PX:
            d, z0, w = std
        found = d <= GOAL_MAX_DIST_PX
        src = ("tap+frame" if zp is not None else "frame") if found else None
        if not found and zp is not None and TAPPED_GOAL_WIDTHS[0] <= 2 * abs(zp) <= TAPPED_GOAL_WIDTHS[1] + 0.5:
            z0, w, src = 0.0, 2 * abs(zp), "tap"
        d, share = frame(z0, w), frame_fit(goal_dt, pano, pose, x0, z0, w, height(w))[1]
        goals.append({"side": side, "x": round(x0, 2), "z": round(float(z0), 2), "width": round(float(w), 2),
                      "height": round(height(w), 2), "valid": src is not None,
                      "endLinesPx": round(dist(line_dt, pose.angles(end_markings(side, pose.L, pose.k)), 12), 2),
                      "frameToWhitePx": round(min(d, 8.0), 2), "inViewShare": round(share, 2),
                      **({"from": src} if src else {})})
    return goals


GOAL_WEIGHT = 3.0  # goal-frame residuals count this much more than line points


def refit_with_goals(mask: np.ndarray, bg: np.ndarray, pano: Pano, pose: PitchPose, sizes: dict) -> PitchPose:
    """Refit the whole-pitch pose on the painted lines plus the detected goal
    frames: goals are 3D, of known size, at the middle of each goal line, so
    they fix the camera height and the far ends' distances where flat lines
    seen at a grazing angle can't."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    line_dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    goal_dt = cv2.distanceTransform((white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    v = pose.vector()
    free = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]  # not w3: see STAGES
    sizes = [(side, w, h) for side, (w, h) in sizes.items()]

    def sample(dt, ang):
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
        r = np.ones(len(x))
        return ok, x, y, r

    for trunc in (40, 12, 6):
        ldt = cv2.GaussianBlur(np.minimum(line_dt, trunc), (0, 0), max(1.0, trunc / 6))
        gdt = cv2.GaussianBlur(np.minimum(goal_dt, trunc), (0, 0), max(1.0, trunc / 6))

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            q = PitchPose(p)
            parts = []
            for dt, ang, wgt in [(ldt, q.angles(pitch_lines(q.L, q.W, q.k)), 1.0)] + [
                    (gdt, q.angles3(*goal_frame(side * q.L / 2, 0.0, w, h)), GOAL_WEIGHT) for side, w, h in sizes]:
                x, y = pano.to_px(ang[:, 0], ang[:, 1])
                ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
                # A goal must stay in view; the part of it the panorama cuts off (a crossbar above
                # the top edge) says nothing either way.
                r = np.zeros(len(x)) if dt is ldt or ok.mean() >= GOAL_MIN_IN_VIEW else np.ones(len(x))
                r[ok] = map_coordinates(dt, [y[ok], x[ok]], order=1) / trunc
                parts.append(wgt * r)
            return np.concatenate(parts)

        sol = least_squares(resid, v[free], loss="soft_l1", f_scale=0.3, x_scale=X_SCALE[free], diff_step=1e-3)
        v[free] = sol.x
    return PitchPose(v)


def draw_goals(bg, pano, pose, goals, path):
    crops = []
    for g in goals:
        img = bg.copy()
        ang = pose.angles(end_markings(g["side"], pose.L, pose.k))
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        for xi, yi in zip(x.astype(int), y.astype(int)):
            if 0 <= xi < pano.w and 0 <= yi < pano.h:
                cv2.circle(img, (xi, yi), 1, (255, 255, 0), -1)
        ang = pose.angles3(*goal_frame(g["x"], g["z"], g["width"], g["height"], step=0.05))
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        for xi, yi in zip(x.astype(int), y.astype(int)):
            cv2.circle(img, (xi, yi), 1, (0, 0, 255) if g["valid"] else (0, 165, 255), -1)
        c = pose.angles3(np.array([[g["x"], g["z"]]]), [1.0])[0]
        cx, cy = pano.to_px(c[0], c[1])
        crop = img[max(0, int(cy) - 110):int(cy) + 150, max(0, int(cx) - 420):int(cx) + 420]
        crop = cv2.resize(crop, (1260, int(1260 * crop.shape[0] / crop.shape[1])))
        cv2.putText(crop, f"{'left' if g['side'] < 0 else 'right'} goal: {'VALID' if g['valid'] else 'rejected'},"
                    f" {g['width']:.2f} x {g['height']:.2f} m; lines {g['endLinesPx']:.1f}px, frame {g['frameToWhitePx']:.1f}px",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        crops.append(crop)
    cv2.imwrite(str(path), np.vstack(crops))


def draw_map(bg: np.ndarray, pano: Pano, pose: PitchPose, goals: list[dict]) -> np.ndarray:
    """The background panorama with the fitted pitch lines (red) and the
    detected goals' frames (yellow posts and crossbar, white ground
    outline of the goal mouth)."""
    img = draw(bg, pano, pose)
    for g in goals:
        if not g["valid"]:
            continue
        ang = pose.angles3(*goal_frame(g["x"], g["z"], g["width"], g["height"], step=0.03))
        x, y = pano.to_px(ang[:, 0], ang[:, 1])
        for xi, yi in zip(x.astype(int), y.astype(int)):
            cv2.circle(img, (xi, yi), 2, (0, 230, 255), -1)
        c = pose.angles3(np.array([[g["x"], g["z"]]]), [g["height"] + 1.0])[0]
        cx, cy = pano.to_px(c[0], c[1])
        cv2.putText(img, f"{g['width']:.1f} x {g['height']:.2f} m", (int(cx) - 70, max(20, int(cy))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 255), 2)
    cv2.putText(img, f"pitch {pose.L:.1f} x {pose.W:.1f} m, camera {pose.h:.2f} m up", (20, pano.h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return img


def goals_main(rec: Path) -> None:
    """Find the on-pitch goals for the current pitch map. Writes
    pitch/goals.json (always in pitch.json's metres), goals.jpg and map.jpg.

    A map from lines alone (needs a normal run first) is corrected with the
    goals when both are found: pitch.json is updated and the lines-only fit
    kept as pitch_lines_only.json. A map fitted with tapped keypoints is
    left as it is and the goals are found on its goal lines
    (goals_on_lines): run this again after every refit, since goals from
    before it are in the old map's metres."""
    out = rec / "pitch"
    pano = Pano()
    bg = cv2.imread(str(out / "background.png"))
    mask = line_mask(bg, paint_colour(rec))
    cur = json.loads((out / "pitch.json").read_text())
    if cur.get("fittedWith", "").endswith("taps"):
        pose = q = pose_from_json(cur)
        taps_path = out / "taps.json"
        goals = goals_on_lines(bg, mask, pano, pose, json.loads(taps_path.read_text()) if taps_path.exists() else {})
        corrected = False
    else:
        base = out / "pitch_lines_only.json"
        if cur.get("fittedWith") != "lines+goals" or not base.exists():
            base.write_text(json.dumps(cur, indent=1))  # a new lines fit: an older one's copy is stale
        pose = pose_from_json(json.loads(base.read_text()))
        goals, q = detect_goals(bg, mask, pano, pose)
        corrected = all(g["valid"] for g in goals)
        if not corrected:
            goals, q = goals_in(goals, q, pose), pose  # the lines fit is kept: the goals in its metres
    for g in goals:
        print(f"{'left ' if g['side'] < 0 else 'right'} goal: {'valid' if g['valid'] else 'REJECTED'}; "
              f"{g['width']} x {g['height']} m at x {g['x']}, z {g['z']}; end markings {g['endLinesPx']} px from paint,"
              f" frame {g['frameToWhitePx']} px from white{' (' + g['from'] + ')' if g.get('from') else ''}")
    draw_goals(bg, pano, q, goals, out / "goals.jpg")
    (out / "goals.json").write_text(json.dumps({"goals": goals}, indent=1))
    if corrected:
        print(f"pitch map corrected: {pose.L:.1f} x {pose.W:.1f} -> {q.L:.1f} x {q.W:.1f} m,"
              f" camera {pose.h:.2f} -> {q.h:.2f} m up")
        (out / "pitch.json").write_text(json.dumps({**pose_json(q), "fittedWith": "lines+goals"}, indent=1))
        cv2.imwrite(str(out / "overlay_goals.jpg"), cv2.resize(draw(bg, pano, q), (pano.w // 3, pano.h // 3)))
    cv2.imwrite(str(out / "map.jpg"), cv2.resize(draw_map(bg, pano, q, goals), (pano.w // 2, pano.h // 2)),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# Tapped keypoints (pitchtap/server.py): name -> pitch (x, z) for a pose, per end. Post bases are
# only known to stand on the goal line (goals vary in width), so they are fitted to it, not to a point.
TAP_PX = 3.0      # how well a tap is placed, panorama pixels
TAP_WEIGHT = 3.0  # a tap's residual counts this much more than a line point's


def tap_targets(pose: PitchPose) -> dict:
    hl, hw, k = pose.L / 2, pose.W / 2, pose.k
    out = {}
    for s, e in ((-1, "left"), (1, "right")):
        x0 = s * hl
        out[f"{e} corner flag"] = (x0, -hw)
        out[f"{e} 18-yard goal-line corner"] = (x0, -k * PEN_HALF)
        out[f"{e} 18-yard front corner"] = (x0 - s * k * PEN_DEPTH, -k * PEN_HALF)
        out[f"{e} 6-yard goal-line corner"] = (x0, -k * GOAL_HALF)
        out[f"{e} 6-yard front corner"] = (x0 - s * k * GOAL_DEPTH, -k * GOAL_HALF)
        out[f"far {e} corner flag"] = (x0, hw)
    out["halfway far end"] = (0.0, hw)
    out["circle near crossing"] = (0.0, -k * CIRCLE_R)
    out["circle far crossing"] = (0.0, k * CIRCLE_R)
    return out


# The pitch check asks for five points (review_main): the four corners, and one point anywhere on the
# halfway line close to the cameras, where the 13 box and circle keypoints had none (pitchfive.py:
# rec4cal's halfway line 8 px from its paint against 38). The older keypoints are still fitted when
# a taps.json has them. Like a post base, the halfway point is only known to lie on its line.
CORNER_TAPS = ("left corner flag", "right corner flag", "far left corner flag", "far right corner flag")
HALFWAY_TAP = "halfway line near the camera"
FIVE_POINTS = (*CORNER_TAPS, HALFWAY_TAP)
HALFWAY_ABOVE_BOTTOM_DEG = 7.0  # review_main offers the halfway point this far above the panorama's bottom edge
EDGE_MARGIN_DEG = 1.0           # ... and a point the fit puts off the panorama this far inside its edge


def on_a_line(name: str) -> bool:
    """A tap fitted to a line of the model, not to a point of it: a post base, the halfway point."""
    return name.endswith("post base") or name == HALFWAY_TAP


def tap_line(pose: PitchPose, name: str, n: int = 400) -> np.ndarray:
    """The line an on_a_line tap lies on, pitch (x, z): its goal line, or the halfway line."""
    x = 0.0 if name == HALFWAY_TAP else (-1 if name.startswith("left") else 1) * pose.L / 2
    return np.c_[np.full(n, x), np.linspace(-pose.W / 2, pose.W / 2, n)]


# The near touchline as its own observation. The line term of the fits (distance to the nearest paint,
# truncated at 40 px or less) gives no pull to a touchline 200 px away, and it samples each marking evenly
# in metres, so the stretch in front of the cameras, which fixes the camera's height and distance, hardly
# counts. The stripe is found from the tapped corner flags instead (each half of the panorama is one
# phone's, and in each the touchline is a great circle from its flag down to the bottom edge or the seam),
# and its centre is compared with the model's near touchline every few degrees of yaw.
NEAR_SEARCH_PX = 12.0    # paint this close to a great circle through the flag counts for it (the search)
NEAR_PROFILE_PX = 45     # the stripe's centre is looked for this far either side of that circle
NEAR_OUTLIER_PX = 6.0    # centres farther than this from the half's own great circle aren't the stripe
NEAR_STRAIGHT_PX = 4.0   # a half's centres lie on one great circle to this (rms): rec8's are within 1.5
NEAR_MIN_SHARE = 0.75    # ... along at least this share of the circle's course through the half
NEAR_MIN_ARC_DEG = 10.0  # ... which is at least this long
NEAR_FLAG_PX = 10.0      # ... and passes this close to the tapped corner flag
NEAR_RISE_DEG = 3.0      # the touchline runs down the panorama from its flag (the goal line runs up, to the far flag)
NEAR_STEP_DEG = 3.0      # one point of the stripe per this much yaw
NEAR_WEIGHT = 3.0        # a stripe point's residual against a line point's, as TAP_WEIGHT
NEAR_HEIGHTS = (2.5, 3.0, 3.5, 4.5)  # camera heights also tried as starts when a stripe was found
NEAR_TAP_WORSE = 1.3     # the fit with the stripe is kept when its tap score is within this of the fit without ...
NEAR_SIZED_WORSE_PX = 2.0  # ... and, with corners only tapped, left the boxes and circle this close to where they were on the paint
NEAR_FIT_PX = 4.0        # ... and it reached the stripe: this close (rms). rec9's best ends 19 px off, the taps 1.8x worse
# Colours tap_paint chooses among. Not blue: its finder also catches white paint (one phone's colour cast
# turns rec6's right half blue; rec7's and rec9's white touchlines pass as blue), and a white field whose
# white stripe failed would be written to paint.json as blue. Not red: never seen on a field. Either can
# still be set in paint.json.
TAP_PAINTS = ("white", "yellow", "orange")


def _unit(yaw_deg, pitch_deg) -> np.ndarray:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.stack([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)], -1)


def _arc(c: np.ndarray, e: np.ndarray, pano: Pano, side: int, step_deg: float):
    """The great circle from direction c towards e (unit, at right angles), as (yaw, pitch, x, y), up to
    where it leaves the panorama or `side`'s half of it."""
    t = np.radians(np.arange(step_deg, 170.0, step_deg))
    d = np.outer(np.cos(t), c) + np.outer(np.sin(t), e)
    yaw = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
    pit = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)))
    x, y = pano.to_px(yaw, pit)
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1) & (yaw * side > 0)
    n = len(ok) if ok.all() else int(np.argmin(ok))
    return yaw[:n], pit[:n], x[:n], y[:n]


def _stripe_centres(mask: np.ndarray, pano: Pano, c: np.ndarray, e: np.ndarray, side: int) -> tuple[np.ndarray, int]:
    """Centres (x, y) of the painted run nearest the great circle, across it, every 0.1 degree along it,
    and how many places were looked at. Across, not per column: the stripe is steep where it runs away
    from the cameras. A run that reaches the end of the profile is a patch, not a stripe."""
    _, _, x, y = _arc(c, e, pano, side, 0.1)
    if len(x) < 3:
        return np.zeros((0, 2)), len(x)
    tx, ty = np.gradient(x), np.gradient(y)
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    nx, ny = -ty / n, tx / n
    s = np.arange(-NEAR_PROFILE_PX, NEAR_PROFILE_PX + 1)
    px, py = np.round(x[:, None] + s * nx[:, None]).astype(int), np.round(y[:, None] + s * ny[:, None]).astype(int)
    ok = (px >= 0) & (px < pano.w) & (py >= 0) & (py < pano.h)
    on = np.zeros(px.shape, bool)
    on[ok] = mask[py[ok], px[ok]] > 0
    out = []
    for i in np.flatnonzero(on.any(axis=1)):
        idx = np.flatnonzero(on[i])
        a = b = idx[np.argmin(np.abs(s[idx]))]
        while a > 0 and on[i, a - 1]:
            a -= 1
        while b < len(s) - 1 and on[i, b + 1]:
            b += 1
        if a > 0 and b < len(s) - 1:
            mid = (s[a] + s[b]) / 2
            out.append((x[i] + mid * nx[i], y[i] + mid * ny[i]))
    return np.array(out).reshape(-1, 2), len(x)


def near_stripe_half(mask: np.ndarray, dist: np.ndarray, pano: Pano, flag_px, side: int) -> dict:
    """One half's near-touchline stripe from its tapped corner flag (panorama px): {"ok", "why", "points"
    (yaw, pitch degrees, one per NEAR_STEP_DEG), "rmsPx", "share", "arcDeg", "flagPx"}. The great circle
    through the flag with the most paint along it, among those that run down the panorama, is refined to
    the paint's own centres, and accepted only when those are straight, nearly unbroken and end at the
    flag: worn paint, clutter, another sport's line or a touchline out of view give ok False."""
    flag = (YAW_RANGE[0] + flag_px[0] * DEG_PER_PX, PITCH_RANGE[0] + flag_px[1] * DEG_PER_PX)
    f = _unit(*flag)
    u = np.cross(f, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(f, u)
    best = (0, None)
    for th in np.radians(np.arange(0.0, 360.0, 0.1)):
        e = u * np.cos(th) + v * np.sin(th)
        _, pit, x, y = _arc(f, e, pano, side, 0.2)
        if len(x) < NEAR_MIN_ARC_DEG / 0.2 or pit[-1] < flag[1] + NEAR_RISE_DEG:
            continue
        n = int((dist[y.astype(int), x.astype(int)] <= NEAR_SEARCH_PX).sum())
        if n > best[0]:
            best = (n, e)
    c, e = f, best[1]
    if e is None:
        return {"ok": False, "why": "no line runs down from the flag"}
    for _ in range(3):  # the circle through the flag, then twice the paint's own
        pts, looked = _stripe_centres(mask, pano, c, e, side)
        if len(pts) < 20:
            return {"ok": False, "why": "no paint along the line from the flag"}
        yaw, pit = YAW_RANGE[0] + pts[:, 0] * DEG_PER_PX, PITCH_RANGE[0] + pts[:, 1] * DEG_PER_PX
        D = _unit(yaw, pit)
        keep = np.ones(len(D), bool)
        for _ in range(4):
            nrm = np.linalg.svd(D[keep])[2][-1]
            r = np.degrees(np.arcsin(np.clip(D @ nrm, -1, 1))) / DEG_PER_PX
            keep = np.abs(r) < max(NEAR_OUTLIER_PX, 2.5 * float(np.sqrt((r[keep] ** 2).mean())))
            if keep.sum() < 20:
                return {"ok": False, "why": "the paint along the line from the flag isn't one line"}
        c = f - (f @ nrm) * nrm
        c /= np.linalg.norm(c)
        e = np.cross(nrm, c) * (1 if np.cross(nrm, c) @ e > 0 else -1)
    out = {"rmsPx": float(np.sqrt((r[keep] ** 2).mean())), "share": float(keep.sum() / max(looked, 1)),
           "arcDeg": 0.1 * looked, "flagPx": float(abs(np.degrees(np.arcsin(f @ nrm))) / DEG_PER_PX)}
    why = [w for w, bad in (("not straight", out["rmsPx"] > NEAR_STRAIGHT_PX), ("broken", out["share"] < NEAR_MIN_SHARE),
                            ("short", out["arcDeg"] < NEAR_MIN_ARC_DEG), ("misses the flag", out["flagPx"] > NEAR_FLAG_PX)) if bad]
    yaw, pit = yaw[keep], pit[keep]
    pick = sorted({int(np.argmin(np.abs(yaw - q))) for q in np.arange(-180.0, 180.0, NEAR_STEP_DEG)
                   if np.abs(yaw - q).min() <= NEAR_STEP_DEG / 4})
    return {**out, "ok": not why and len(pick) >= 3, "why": ", ".join(why) or ("ok" if len(pick) >= 3 else "short"),
            "points": np.c_[yaw[pick], pit[pick]]}


def near_stripe(mask: np.ndarray, pano: Pano, obs: dict) -> tuple[np.ndarray | None, dict]:
    """The near touchline's painted stripe in `mask`, from the tapped corner flags (obs, panorama px):
    (points along its centre as yaw, pitch degrees, or None when neither half has a clean stripe; what
    each half gave, by "left"/"right"). A half without a tapped flag isn't looked for."""
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    halves = {}
    for side, e in ((-1, "left"), (1, "right")):
        tap = obs.get(f"{e} corner flag")
        halves[e] = near_stripe_half(mask, dist, pano, tap, side) if tap is not None else {"ok": False, "why": "flag not tapped"}
    good = [h["points"] for h in halves.values() if h["ok"]]
    return (np.concatenate(good) if good else None), halves


def near_line_px(pose: PitchPose, line: np.ndarray) -> np.ndarray:
    """How far the stripe's points (yaw, pitch degrees) are from the pose's near touchline, panorama px,
    by direction: from each point to the nearest place on the model's line, wherever that is (below the
    panorama's bottom edge too). The distance across the line, not down the panorama: where the line runs
    away from the cameras it is steep, and a small step along it is a large vertical one. Signed by the
    side of the line the point is on. The line is sampled evenly by direction from the camera's foot.
    Any pose gives a line: a fit's trial steps go through pitches of negative length (rec8 with six
    taps: -19 m), which left no line to measure to and stopped the run."""
    d, hl = max(abs(-pose.W / 2 - pose.cz), 0.05), max(abs(pose.L) / 2, 1.0)
    xs = np.unique(np.clip(pose.cx + d * np.tan(np.radians(np.linspace(-89.9, 89.9, 800))), -hl, hl))
    m = pose.angles(np.c_[xs, np.full_like(xs, -pose.W / 2)]) / DEG_PER_PX
    a, ab = m[:-1], m[1:] - m[:-1]
    ap = line[:, None, :] / DEG_PER_PX - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    off = ap - t[..., None] * ab
    dist = np.hypot(off[..., 0], off[..., 1])
    i, j = np.arange(len(line)), np.argmin(dist, axis=1)
    side = ab[j, 0] * ap[i, j, 1] - ab[j, 1] * ap[i, j, 0]
    return dist[i, j] * np.where(side < 0, -1.0, 1.0)


def near_line_errors(pose: PitchPose, line: np.ndarray | None) -> tuple[float, float]:
    """(rms, worst) of near_line_px; zeros without a stripe."""
    if line is None or not len(line):
        return 0.0, 0.0
    r = near_line_px(pose, line)
    return float(np.sqrt((r ** 2).mean())), float(np.abs(r).max())


def tap_paint(bg: np.ndarray, pano: Pano, obs: dict, verbose: bool = True) -> tuple[str | None, np.ndarray | None, dict]:
    """The paint colour whose near-touchline stripe ends at the tapped corner flags: (colour or None when
    no colour has one, its stripe's points, each colour's halves). On a field with two sports' lines the
    white mask's "touchline" can be the other sport's (rec8: football in orange, fitted against white
    because no paint.json said otherwise; the fit sat on a white line 200 px from the orange one).
    White when it has a clean stripe from every tapped flag, without looking further. Otherwise the
    colour (TAP_PAINTS) with the most clean halves, white and then the earlier on a tie (rec8's orange
    paint passes as yellow and as orange): white clean in one half only can be the other sport's line
    (rec8's white is kept out by its straightness alone, 6.8 and 9.6 px for 4), and is the field's own
    where the other half is worn or cluttered (rec6). Nothing is looked for with no flag tapped."""
    flags = [e for e in ("left", "right") if f"{e} corner flag" in obs]
    found = {}
    for paint in TAP_PAINTS if flags else ():
        line, halves = near_stripe(line_mask(bg, paint), pano, obs)
        found[paint] = (line, halves)
        if verbose:
            print(f"  {paint:7s} " + "; ".join(f"{e} {stripe_words(h)}" for e, h in halves.items()), flush=True)
        if paint == "white" and all(halves[e]["ok"] for e in flags):
            break
    n_ok = {p: sum(h["ok"] for h in halves.values()) for p, (_, halves) in found.items()}
    best = max(found, key=n_ok.get, default=None)  # max keeps the first on a tie
    info = {p: halves for p, (_, halves) in found.items()}
    return (best, found[best][0], info) if best and n_ok[best] else (None, None, info)


def stripe_words(h: dict) -> str:
    if "rmsPx" not in h:
        return f"none ({h['why']})"
    return (f"{'stripe' if h['ok'] else 'none (' + h['why'] + ')'}: {h['arcDeg']:.0f} deg, straight to {h['rmsPx']:.1f} px,"
            f" {100 * h['share']:.0f}% painted, {h['flagPx']:.1f} px from the flag")


TAP_FIRST_MIN = 6        # the taps alone are fitted first when there are at least this many keypoints ...
TAP_FIRST_SIZED = 2      # ... this many of them on a box or the circle (corners don't say how big the pitch is)
SIZED_MARKINGS = tuple(range(5, 20))        # _elements: the centre circle and both ends' boxes and arcs
SIZE_SCALES = np.geomspace(0.45, 1.6, 81)   # sizes tried for a pitch known by its corners only (fit_taps_alone)
TAP_FIRST_HEIGHTS = (2.0, 3.0, 4.5, 6.0, 8.0)  # camera heights the taps-alone fit is tried from (START_POSE)
# With the lines. w3 too: the taps pin it down. Not with the near touchline's stripe in the fit
# (fit_lines_and_taps): the stripe says what w3 was for, and free it only trades with the camera's height
# (rec8: 9.9 degrees in a fit on the wrong line; 0.1 to 0.6 on the right one, the height 0.25 m lower).
TAP_FREE = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)


def _to_polyline(x: np.ndarray, y: np.ndarray, p) -> float:
    """Distance from p to the polyline through (x, y), px: to its segments, so that it changes smoothly
    as the line moves (to the nearest vertex it wouldn't, and the halfway point is its line's only tap)."""
    a, b = np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", np.asarray(p) - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - np.asarray(p), axis=1)
    return float(np.min(d)) if len(d) and np.isfinite(d).any() else 1e4


def tap_residuals(pose: PitchPose, pano: Pano, obs: dict) -> np.ndarray:
    """Taps (name -> panorama px) against the pose, in px: x and y for each
    keypoint, then each post base's distance from its goal line and the
    halfway point's from the halfway line."""
    points = [n for n in obs if not on_a_line(n)]
    tg = tap_targets(pose)
    r = []
    if points:
        a = pose.angles(np.array([tg[n] for n in points]))
        x, y = pano.to_px(a[:, 0], a[:, 1])
        r.append((np.c_[x, y] - np.array([obs[n] for n in points])).ravel())
    for n in obs:
        if on_a_line(n):
            a = pose.angles(tap_line(pose, n))
            x, y = pano.to_px(a[:, 0], a[:, 1])
            r.append([_to_polyline(x, y, obs[n])])
    return np.concatenate(r) if r else np.zeros(0)


def tap_errors(pose: PitchPose, pano: Pano, obs: dict) -> dict:
    """How far each tap is from where the pose puts it, px."""
    points = [n for n in obs if not on_a_line(n)]
    res = tap_residuals(pose, pano, obs)
    return dict(zip(points + [n for n in obs if on_a_line(n)],
                    np.r_[np.hypot(res[:2 * len(points):2], res[1:2 * len(points):2]), np.abs(res[2 * len(points):])].tolist()))


def tap_score(errors: dict) -> float:
    """One number for a fit's tap errors (median + worst / 4, as jointfit.py search); inf when not finite."""
    e = np.array(list(errors.values()), float)
    return float(np.median(e) + e.max() / 4) if len(e) and np.isfinite(e).all() else float("inf")


def fit_lines_and_taps(dist: np.ndarray, pano: Pano, v0, obs: dict, near: np.ndarray | None = None,
                       only=None) -> PitchPose:
    """The lines and the taps together, from pose vector v0, coarse to fine; with `near` (near_stripe's
    points) the near touchline's stripe too, and w3 held at 0 (see TAP_FREE). `only`: the markings
    fitted (_elements' indices), for a format whose boxes aren't the modelled ones (FORMATS)."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    v, free = np.array(v0, float), list(TAP_FREE)
    if near is not None:
        free.remove(11)
        v[11] = 0.0
    for trunc in (40, 12, 6):
        dt = cv2.GaussianBlur(np.minimum(dist, trunc), (0, 0), max(1.0, trunc / 6))

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            pose = PitchPose(p)
            a = pose.angles(pitch_lines(pose.L, pose.W, pose.k, only=only))
            x, y = pano.to_px(a[:, 0], a[:, 1])
            ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
            r = np.zeros(len(x))
            r[ok] = map_coordinates(dt, [y[ok], x[ok]], order=1)
            parts = [r / trunc, TAP_WEIGHT * tap_residuals(pose, pano, obs) / TAP_PX]
            if near is not None:
                parts.append(NEAR_WEIGHT * near_line_px(pose, near) / TAP_PX)
            return np.concatenate(parts)

        v[free] = least_squares(resid, v[free], loss="soft_l1", f_scale=0.3, x_scale=X_SCALE[free], diff_step=1e-3).x
    return PitchPose(v)


# The game's format (pitch/format.json, from the pitch check): which goals stand on the pitch and how long
# it can be. Corners and touchlines fit a pitch at any size (camera and pitch grown together look the
# same), and paint only sizes it where the boxes and circle stand out (rec8, painted for several sports:
# 68 x 40 m for 101 x 60, every size from 60 to 120 m as well on the paint). A goal's width does: on the
# six bench maps the width both goals' frames fit best is 7.3 to 7.9 m for 7.32 (goal_width_seen).
# Widths are US Soccer's and the FA's small-sided goals (18.5, 21, 16 and 12 ft); only 11v11's markings
# are modelled, so the smaller formats are fitted and drawn by their outline and halfway line.
FORMATS = {"11v11": {"goals": (7.32,), "length": (85.0, 125.0), "markings": None},
           "9v9": {"goals": (6.40, 4.88), "length": (55.0, 85.0), "markings": (0, 1, 2, 3, 4)},
           "7v7": {"goals": (5.64, 3.66, 4.88), "length": (40.0, 70.0), "markings": (0, 1, 2, 3, 4)}}
GOAL_POSTS_M = 0.10        # a frame fits best over its posts' outsides: 7.4 m for 7.32 on the bench
GOAL_SEEN_WIDTHS = (2.0, 13.0)  # looked for, in the map's own metres (its size isn't known yet)
# A size the goals put within this of the fit's isn't changed. Where the paint sized the pitch the goals
# only overrule it when they are far apart: a goal's width reads 3 to 5% differently from one fit of the
# same pitch to the next (rec3: 7.4 m on its saved map, 7.1 on a five-point fit the paint had sized
# right at 110.5 m, which the goals then made 115.7), and a size the paint got wrong is wrong by more
# (rec8: 68 m for 101). Where nothing else sized it (a format without modelled boxes) the goals do.
GOAL_SIZE_TOL = 0.04
GOAL_REFIT_HEIGHT = 1.3    # the refit at the goals' size may move the camera's height by this factor, no more
GOAL_OVER_PAINT_TOL = 0.10


def game_format(rec: Path) -> str:
    path = rec / "pitch" / "format.json"
    f = json.loads(path.read_text()).get("format") if path.exists() else None
    return f if f in FORMATS else "11v11"


def goal_width_seen(goal_dt: np.ndarray, pano: Pano, pose: PitchPose) -> tuple[float, float, int] | None:
    """The goals' width in the pose's own metres, whatever its size: the one
    width whose frame lies best on white structure at both ends, centred
    near each goal line's middle, the height a third of it (as goals are
    made; a little slack for the bar). (width, px from white, goals seen),
    or None when no frame is found. Both ends together: one goal alone also
    fits its net's stays or one post and a stanchion (rec6's right: 5.8 m
    as well as 7.4)."""
    widths = np.arange(GOAL_SEEN_WIDTHS[0], GOAL_SEEN_WIDTHS[1] + 1e-6, 0.1)
    per = []
    for side in (-1, 1):
        d = np.array([min(frame_fit(goal_dt, pano, pose, side * pose.L / 2, z0, w, w / 3 * (1 + up))[0]
                          for z0 in np.arange(-0.3, 0.31, 0.1) * w for up in (0.0, 0.04, 0.08)) for w in widths])
        if np.isfinite(d).any():
            per.append(d)
    if not per:
        return None
    cost = np.max(per, axis=0)
    i = int(np.argmin(cost))
    return (float(widths[i]), float(cost[i]), len(per)) if cost[i] <= GOAL_MAX_DIST_PX else None


def size_by_goals(goal_dt: np.ndarray, pano: Pano, pose: PitchPose, fmt: str) -> tuple[float, float, float] | None:
    """(factor to grow the pose by, the goal's real width, its width in the
    pose's metres): the format's goal that leaves the pitch a length the
    format has. None without goals in the picture, or when none does.

    A fit whose size nothing held can come out any size (an outline and five
    points: 132 m on a Mac and 237 m on Linux from the same start, the same
    picture both), and at 237 m a 7.32 m goal is 17 m wide in the fit's
    metres, outside the widths looked for. So a pose longer or shorter than
    the format's pitches is first brought to the middle of them."""
    lo, hi = FORMATS[fmt]["length"]
    pre = 1.0 if lo <= pose.L <= hi else (lo + hi) / 2 / pose.L
    at = pose if pre == 1.0 else PitchPose(grown(pose.vector(), pre))
    seen = goal_width_seen(goal_dt, pano, at)
    if seen is None:
        return None
    for gw in FORMATS[fmt]["goals"]:
        f = (gw + GOAL_POSTS_M) / seen[0]
        if lo <= f * at.L <= hi:
            return f * pre, gw, seen[0] / pre
    return None


def grown(v, f: float) -> np.ndarray:
    """The same picture from a pitch and camera `f` times the size."""
    v = PitchPose(v).vector()
    v[[0, 1, 2, 6, 7]] *= f
    return v


def taps_sized(obs: dict) -> bool:
    """Do the taps say how big the pitch is: enough keypoints, some of them on a box or the circle?"""
    points = [n for n in obs if not on_a_line(n)]
    return len(points) >= TAP_FIRST_MIN and sum("yard" in n or "circle" in n for n in points) >= TAP_FIRST_SIZED


def sized_off_paint(dist: np.ndarray, pano: Pano, pose: PitchPose, trunc: float = 40.0) -> float:
    """How far the boxes and the centre circle lie from the paint, mean px (each point at most `trunc`):
    the markings that have one size on every pitch, so they tell a pitch from the same corners seen by
    a lower camera on a smaller one. rec9, five points: 1.1 px on its map, 13 to 16 on fits with the
    camera 3 m up for 6.2 that sat as well on the corners and on the near touchline's stripe."""
    from scipy.ndimage import map_coordinates

    a = pose.angles(pitch_lines(pose.L, pose.W, pose.k, only=SIZED_MARKINGS))
    x, y = pano.to_px(a[:, 0], a[:, 1])
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    return float(np.minimum(map_coordinates(dist, [y[ok], x[ok]], order=1), trunc).mean()) if ok.sum() > 50 else trunc


def fit_taps_alone(pano: Pano, v0, obs: dict, dist: np.ndarray | None = None,
                   length: float | None = None) -> PitchPose | None:
    """The pose that puts the keypoints on their taps, with no warp: from v0
    and from START_POSE at several camera heights, the closest. With
    keypoints on a box or the circle (TAP_FIRST_MIN, TAP_FIRST_SIZED) the
    taps say it all. With the four corners and none of those (the pitch
    check's five points) they don't say how big the pitch is: camera and
    pitch grown together look the same at the corners. The length is then
    held, and the size searched for where the boxes and the centre circle,
    which don't grow, lie best on the paint (`dist`, the distance to it).
    With `length` (a format without modelled boxes) the pitch is left that
    long: its size is the goals' to say (refit_with_taps).
    None with too few taps to say, or when no start gives a camera above
    the ground."""
    from scipy.optimize import least_squares

    by_size = taps_sized(obs) and length is None
    if not by_size and ((dist is None and length is None) or not all(n in obs for n in CORNER_TAPS)):
        return None
    free, best = ([0, 1, 2, 3, 4, 5, 6, 7] if by_size else [0, 1, 2, 3, 4, 5, 7]), None
    starts = [PitchPose(v0).vector()]
    for h in TAP_FIRST_HEIGHTS:
        starts.append(PitchPose(START_POSE).vector())
        starts[-1][2] = h
    for v in starts:
        v[9:] = 0.0

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            return tap_residuals(PitchPose(p), pano, obs) / TAP_PX

        sol = least_squares(resid, v[free], x_scale=X_SCALE[free], diff_step=1e-3)
        v[free] = sol.x
        if v[2] > 0.5 and np.isfinite(sol.cost) and (best is None or sol.cost < best[0]):
            best = (sol.cost, v.copy())
    if best is None or by_size:
        return PitchPose(best[1]) if best else None
    if length is not None:
        return PitchPose(grown(best[1], length / best[1][6]))
    ok = [f for f in SIZE_SCALES if PLAUSIBLE_L[0] <= f * best[1][6] <= PLAUSIBLE_L[1]]
    return PitchPose(grown(best[1], min(ok, key=lambda f: sized_off_paint(dist, pano, PitchPose(grown(best[1], f)))))) if ok else None


def unit_scale(v) -> np.ndarray:
    """The same pose with its markings at their standard size (k = 1): the camera's place and height and
    the pitch's size divided by k, which leaves every direction as it was. The tap fits hold k, and their
    own starts have k = 1; a current fit with another k (rec4cal's adopted map: 1.034) gave the same
    picture as 105.1 x 62.0 m or 101.6 x 59.9 m, whichever start happened to win."""
    v = PitchPose(v).vector()
    v[[0, 1, 2, 6, 7]] /= v[8]
    v[8] = 1.0
    return v


def refit_with_taps(dist: np.ndarray, pano: Pano, v0, obs: dict, verbose: bool = True,
                    near: np.ndarray | None = None, goal_dt: np.ndarray | None = None,
                    fmt: str = "11v11") -> tuple[PitchPose, str]:
    """The pitch from the lines and the taps: (pose, which start it came
    from), in metres with the markings at their standard size (unit_scale).
    Fitted from the current pose and, with enough taps, from the
    pose the taps alone give; the fit that leaves the taps closer
    (tap_score) is kept. From a current fit that is far off, the lines
    hold the refit in the wrong place whatever the taps say: on rec8 (first
    fit 103 m long, camera 8 m up, taps 327 px off) it settled at 113 x 65
    m with taps up to 75 px off, and from the taps alone at 102 x 60 m, the
    size the same field has on rec7 and rec9, with the worst 15 px.

    With `near` (near_stripe's points along the near touchline's paint) the
    pitch is fitted again with the stripe in every fit, the starts also
    tried at NEAR_HEIGHTS, and the choice among them by the taps' rms
    distance plus the stripe's: the taps say little about the ground in
    front of the cameras (none is there), so a fit can sit on them with the
    camera at the wrong height and the near touchline far from its paint
    (rec8: 2.89 m up for 3.6, the taps as close). Rms for both, not the
    tap score: along the camera's height the fits are nearly as good (rec8's
    starts end 3.5 to 3.8 m up, tap score plus stripe 13.3 to 13.8 px), and
    the rms tells the one with a tap 27 px off from those with 21. That fit is kept unless it
    leaves the taps clearly farther off than the fit without the stripe
    (NEAR_TAP_WORSE) or doesn't reach the stripe (NEAR_FIT_PX): where the panorama's near edge and the taps can't
    both be met (rec6, rec9: the stripe costs the centre circle or the
    corner flags 50 px), the taps are the ones on the far field, where a
    pixel is metres.

    Taps that don't say how big the pitch is (the pitch check's five
    points; any taps on a format whose boxes aren't modelled) leave the
    size to the paint, and then to the goals: with `goal_dt` (the distance
    to white structure) the fit is grown to where both goals are the
    format's width (size_by_goals) and fitted once more from there."""
    only = FORMATS[fmt]["markings"]
    unsized = not taps_sized(obs) or only is not None
    by_paint = unsized and only is None  # corners only: the boxes and circle on the paint say which size is right
    pose, start = _refit_with_taps(dist, pano, v0, obs, verbose, near, by_paint, only,
                                   None if only is None else float(np.mean(FORMATS[fmt]["length"])))
    if not unsized or goal_dt is None:
        return pose, start
    sized = size_by_goals(goal_dt, pano, pose, fmt)
    if sized is None:
        if verbose:
            print(f"  no {fmt} goals found to size the pitch by: its size is the paint's" if only is None else
                  f"  no {fmt} goals found to size the pitch by: its SIZE IS NOT KNOWN ({pose.L:.0f} m is a guess)")
        return pose, start + ("" if only is None else ", size not known")
    f, gw, seen = sized
    if verbose:
        print(f"  goals: {seen:.1f} m wide on this fit, {gw} m in a {fmt} game: the pitch is {f * pose.L:.1f} m long by them")
    if abs(f - 1) <= (GOAL_OVER_PAINT_TOL if by_paint else GOAL_SIZE_TOL):
        return pose, start + ", the goals agree on its size"
    with_near = near if start.endswith("with the near touchline") else None
    again = fit_lines_and_taps(dist, pano, grown(pose.vector(), f), obs, with_near, only)
    more = size_by_goals(goal_dt, pano, again, fmt)
    # The picture as fitted, at the goals' size, whatever the refit made of the size: where nothing but
    # the goals holds it, the refit lets it go again (CI's Linux: 120 m from a 104 m start). By the
    # goals as they read on the refit, or, if they can't be read on it, as they read before it.
    again = PitchPose(grown(again.vector(), more[0] if more is not None else f * pose.L / again.L))
    # ... and only if the refit is still the same camera: with no boxes on the paint to hold it, it also
    # lets the camera's height go (the same run: 0.57 m up for 3.0, the taps as close through the warp).
    held = PitchPose(grown(pose.vector(), f))
    e0, e1 = tap_score(tap_errors(held, pano, obs)), tap_score(tap_errors(again, pano, obs))
    if not 1 / GOAL_REFIT_HEIGHT <= again.h / held.h <= GOAL_REFIT_HEIGHT or e1 > max(2 * e0, e0 + 5.0):
        if verbose:
            print(f"  the refit at the goals' size moved the camera to {again.h:.2f} m up (taps {e1:.1f} px for {e0:.1f}):"
                  f" the fit is kept as it was, at that size")
        again = held
    return again, start + f", sized by the goals (was {pose.L:.1f} m long)"


def _refit_with_taps(dist, pano, v0, obs, verbose, near, by_paint, only, length) -> tuple[PitchPose, str]:

    def best_of(tried, near):
        best = None
        for name, v in tried:
            pose = fit_lines_and_taps(dist, pano, v, obs, near, only)
            e = tap_errors(pose, pano, obs)
            rms, worst = near_line_errors(pose, near)
            s = tap_score(e) if near is None else float(np.sqrt(np.mean(np.square(list(e.values()))))) + rms
            s += sized_off_paint(dist, pano, pose) if by_paint else 0.0
            s = s if pose.h > 0.5 and np.isfinite(s) else float("inf")
            if by_paint and not PLAUSIBLE_L[0] <= pose.L <= PLAUSIBLE_L[1]:
                # Where the boxes and circle aren't on the paint nothing holds this fit: on an outline
                # alone the same start ended 132 m long on a Mac and, on CI's x86 Linux, 237 m with the
                # camera a metre up, the taps as close. A pitch no pitch is as long as is not the one.
                s = float("inf")
            if verbose:
                print(f"  from {name}: taps median {np.median(list(e.values())):.1f} px, worst {max(e.values()):.1f}; "
                      + (f"near touchline rms {rms:.1f} px, worst {worst:.1f}; " if near is not None else "")
                      + f"pitch {pose.L:.1f} x {pose.W:.1f} m, camera {pose.h:.2f} m up", flush=True)
            if best is None or s < best[0]:
                best = (s, pose, name)
        return best[1], best[2]

    v0 = unit_scale(v0)
    tried = [("the current fit", v0)]
    alone = fit_taps_alone(pano, v0, obs, dist, length)
    if alone is not None:
        tried.append(("the taps alone", alone.vector()))
    plain, start = best_of(tried, None)
    if near is None:
        return plain, start
    if verbose:
        print("  with the near touchline:")
    name, v = tried[-1]  # the taps alone when there are enough of them, else the current fit
    pose, start_near = best_of(tried + [(f"{name}, camera {h} m up", np.r_[v[:2], h, v[3:]]) for h in NEAR_HEIGHTS], near)
    if (pose.h > 0.5 and near_line_errors(pose, near)[0] <= NEAR_FIT_PX
            and tap_score(tap_errors(pose, pano, obs)) <= NEAR_TAP_WORSE * tap_score(tap_errors(plain, pano, obs))
            and (not by_paint or sized_off_paint(dist, pano, pose) <= sized_off_paint(dist, pano, plain) + NEAR_SIZED_WORSE_PX)):
        return pose, start_near + ", with the near touchline"
    if verbose:
        print("  the near touchline's paint and the taps can't both be met: the fit without it is kept")
    return plain, start + ", without the near touchline"


def taps_main(rec: Path) -> None:
    """Refit the pitch with the lines plus tapped keypoints (pitch/taps.json, from
    pitchtap/server.py), starting from the current pitch.json and from the taps alone
    (refit_with_taps). Writes pitch.json ("fittedWith": "lines+taps"; the previous fit
    is kept as pitch_before_taps.json), overlay_taps.jpg, and prints how far each tap
    ends up from its keypoint.

    The near touchline's painted stripe, found from the tapped corner flags
    (near_stripe), is fitted too; without a clean one the refit is from the lines and
    the taps only. Without pitch/paint.json (or with "auto" in it) the paint is the colour whose stripe ends
    at the flags (tap_paint), and paint.json is written with it so that the goals step
    and later runs use the same lines."""
    out = rec / "pitch"
    pano = Pano()
    bg = cv2.imread(str(out / "background.png"))
    taps = {n: t for n, t in json.loads((out / "taps.json").read_text()).items() if not t.get("skipped")}
    j = json.loads((out / "pitch.json").read_text())
    (out / "pitch_before_taps.json").write_text(json.dumps(j, indent=1))
    v = pose_from_json(j).vector()
    obs = {n: np.array(pano.to_px(np.array([taps[n]["yaw"]]), np.array([taps[n]["pitch"]]))).ravel() for n in taps}
    unknown = [n for n in obs if not on_a_line(n) and n not in tap_targets(pose_from_json(j))]
    for n in unknown:
        print(f"not a point of the pitch, left out: {n}")
        obs.pop(n)
    print(f"{sum(not on_a_line(n) for n in obs)} tapped keypoints, {sum(n.endswith('post base') for n in obs)} post bases"
          + (", the halfway line near the cameras" if HALFWAY_TAP in obs else ""))
    if paint_colour(rec, "auto") != "auto":
        paint = paint_colour(rec)
        mask = line_mask(bg, paint)
        near, halves = near_stripe(mask, pano, obs)
        print(f"paint: {paint} (pitch/paint.json)")
        if near is None:  # worn paint, or the wrong colour in the file (rec8 with "white": the old wrong map, no word why)
            other = tap_paint(bg, pano, obs, verbose=False)[0]
            if other not in (None, paint):
                print(f"WARNING: no clean near touchline in {paint}, but {other} paint has one that ends at the tapped corner"
                      f" flags. If the football lines are {other}, set it in pitch/paint.json and run this again.")
    else:
        print("no paint colour in pitch/paint.json: looking for the one whose near touchline ends at the tapped corner flags")
        paint, near, info = tap_paint(bg, pano, obs)
        if paint is None:
            paint = "white"
            print("paint: white (no colour has a clean near touchline; paint.json not written)")
        else:
            (out / "paint.json").write_text(json.dumps({"paint": paint, "chosenBy": "taps"}, indent=1))
            print(f"paint: {paint} -> {out / 'paint.json'}")
        mask, halves = line_mask(bg, paint), info.get(paint, {e: {"ok": False, "why": "flag not tapped"} for e in ("left", "right")})
    if near is None:
        print("near touchline: no clean stripe found (" + "; ".join(f"{e}: {h['why']}" for e, h in halves.items())
              + "): refitting from the lines and the taps only")
    else:
        print("near touchline: " + "; ".join(f"{e} {stripe_words(h)}" for e, h in halves.items()) + f"; {len(near)} points")
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    if fit_taps_alone(pano, unit_scale(v), obs, dist) is None:
        print("WARNING: these taps don't fix the pitch on their own (not all four corners, and too few box or circle"
              " keypoints): the refit starts from the current fit only, and is as good as that was.")
    fmt = game_format(rec)
    goal_dt = cv2.distanceTransform((white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    print(f"format: {fmt}" + ("" if (out / "format.json").exists() else " (no pitch/format.json)"))
    pose, start = refit_with_taps(dist, pano, v, obs, near=near, goal_dt=goal_dt, fmt=fmt)
    print(f"kept the fit from {start}")
    for n, e in tap_errors(pose, pano, obs).items():
        print(f"  {n:30s} {e:5.1f} px from the fit")
    e = list(tap_errors(pose, pano, obs).values())
    print(f"pitch {pose.L:.1f} x {pose.W:.1f} m, camera {pose.h:.2f} m up, "
          f"{-pose.cz - pose.W / 2:.2f} m behind the near touchline; warp {np.round(pose.warp_json(), 2).tolist()} deg")
    print(f"taps median {np.median(e):.1f} px, worst {max(e):.1f}; {paint} paint; near touchline "
          + ("rms {:.1f} px, worst {:.1f} from its paint, by direction".format(*near_line_errors(pose, near))
             + ("" if start.endswith("with the near touchline") else " (NOT fitted: check overlay_taps.jpg near the cameras)")
             if near is not None else "not measured (no clean stripe)"))
    if not plausible(pose) or -pose.cz < pose.W / 2:
        print("WARNING: this isn't a football pitch seen from beside it"
              + (" (the camera is inside the pitch)" if -pose.cz < pose.W / 2 else "")
              + ": the taps don't fix the pitch's size. Tap both corner flags and the keypoints that were skipped.")
    (out / "pitch.json").write_text(json.dumps({**pose_json(pose), "fittedWith": "lines+taps", "format": fmt,
                                                "sizedBy": ("goals" if "sized by the goals" in start
                                                            or ("goals agree" in start and FORMATS[fmt]["markings"] is not None)
                                                            else "unknown" if "size not known" in start
                                                            else "taps" if taps_sized(obs) and FORMATS[fmt]["markings"] is None
                                                            else "paint")}, indent=1))
    img = draw(bg, pano, pose, FORMATS[fmt]["markings"])
    for n in obs:
        cv2.drawMarker(img, tuple(int(c) for c in obs[n]), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(out / "overlay_taps.jpg"), cv2.resize(img, (pano.w // 2, pano.h // 2)), [cv2.IMWRITE_JPEG_QUALITY, 90])


def review_points(pose: PitchPose, unseen=()) -> tuple[dict, list]:
    """Where the fit puts the pitch check's five points (FIVE_POINTS), panorama degrees, and which of
    them it puts off the panorama. Those are given just inside its edge, to be dragged from there or
    said not to be seen: they are not where the fit has them, so they can't be kept as they are. The
    halfway point is where the fit's halfway line is HALFWAY_ABOVE_BOTTOM_DEG above the bottom edge, or
    at its near end when that is higher in the picture.

    Corners alone fix the pitch only when all four are there (fit_taps_alone). When the fit puts one off
    the panorama, or the last answer said one can't be seen (`unseen`), the box and circle keypoints the
    check asked for until 2026-12 are offered too, the ones in the picture: rec8's far corners are above
    its panorama's top edge, and its three points left gave a 106 x 66 m pitch 95 px off its paint."""
    tg = tap_targets(pose)
    ang = {n: pose.angles(np.array([tg[n]]))[0] for n in CORNER_TAPS}
    a = pose.angles(tap_line(pose, HALFWAY_TAP, 2000))
    seen = np.flatnonzero((a[:, 1] <= PITCH_RANGE[1] - HALFWAY_ABOVE_BOTTOM_DEG) & (a[:, 1] >= PITCH_RANGE[0])
                          & (a[:, 0] > YAW_RANGE[0]) & (a[:, 0] < YAW_RANGE[1]))
    ang[HALFWAY_TAP] = a[seen[0]] if len(seen) else np.array([0.0, PITCH_RANGE[1] - HALFWAY_ABOVE_BOTTOM_DEG])
    fit, off = {}, []
    for n in FIVE_POINTS:
        y, p = float(ang[n][0]), float(ang[n][1])
        cy = min(max(y, YAW_RANGE[0] + EDGE_MARGIN_DEG), YAW_RANGE[1] - EDGE_MARGIN_DEG)
        cp = min(max(p, PITCH_RANGE[0] + EDGE_MARGIN_DEG), PITCH_RANGE[1] - EDGE_MARGIN_DEG)
        if not (YAW_RANGE[0] <= y <= YAW_RANGE[1] and PITCH_RANGE[0] <= p <= PITCH_RANGE[1]) or not np.isfinite([y, p]).all():
            off.append(n)
            cy, cp = (cy, cp) if np.isfinite([cy, cp]).all() else (0.0, PITCH_RANGE[0] + EDGE_MARGIN_DEG)
        fit[n] = {"yaw": round(cy, 3), "pitch": round(cp, 3)}
    if any(n in off or n in unseen for n in CORNER_TAPS):
        for n, xz in tg.items():
            y, p = (float(c) for c in pose.angles(np.array([xz]))[0])
            if n not in fit and YAW_RANGE[0] < y < YAW_RANGE[1] and PITCH_RANGE[0] < p < PITCH_RANGE[1]:
                fit[n] = {"yaw": round(y, 3), "pitch": round(p, 3)}
    return fit, off


def review_main(rec: Path) -> None:
    """Export the current fit for review in pitchtap/server.py: every marking
    and goal frame as polylines in panorama degrees, and where the fit puts
    the five points the pitch check asks for (review_points). Writes
    pitch/review.json."""
    out = rec / "pitch"
    pose = load_pose(rec)
    goals_path = out / "goals.json"
    goals = json.loads(goals_path.read_text())["goals"] if goals_path.exists() else []
    lines = []
    fmt = game_format(rec)
    only = FORMATS[fmt]["markings"]  # a format whose boxes aren't modelled is drawn by its outline and halfway line
    for i, e in enumerate(_elements(pose.L, pose.W, pose.k)):
        if only is not None and i not in only:
            continue
        if e[0] == "seg":
            xz = np.linspace(e[1], e[2], 200)
        else:
            _, (cx, cz), r, t0, t1 = e
            t = np.linspace(t0, t1, 200)
            xz = np.c_[cx + r * np.cos(t), cz + r * np.sin(t)]
        lines.append(np.round(pose.angles(xz), 3).tolist())
    frames = []
    for g in goals:
        w2 = g["width"] / 2
        corners = [(g["z"] - w2, 0.0), (g["z"] - w2, g["height"]), (g["z"] + w2, g["height"]), (g["z"] + w2, 0.0)]
        a = pose.angles3(np.array([[g["x"], z] for z, _ in corners]), [h for _, h in corners])
        frames.append({"side": "left" if g["side"] < 0 else "right", "valid": g["valid"],
                       "widthM": g["width"], "heightM": g["height"], "deg": np.round(a, 3).tolist()})
    taps_path = out / "taps.json"
    taps = json.loads(taps_path.read_text()) if taps_path.exists() else {}
    fit, off = review_points(pose, [n for n, t in taps.items() if t.get("skipped")])
    (out / "review.json").write_text(json.dumps({
        "pitch": {"lengthM": round(pose.L, 2), "widthM": round(pose.W, 2), "cameraHeightM": round(pose.h, 2),
                  "fittedWith": json.loads((out / "pitch.json").read_text()).get("fittedWith", "lines"),
                  "format": fmt, "sizedBy": json.loads((out / "pitch.json").read_text()).get("sizedBy")},
        "lines": lines, "goals": frames, "points": fit, "pointsOffPanorama": off,
        # background.png's pixels <-> panorama degrees, so a page or app can draw the
        # fit over it: x = (yaw - yawRange[0]) / degPerPx, y = (pitch - pitchRange[0]) / degPerPx
        "panorama": {"image": "background.png", "degPerPx": DEG_PER_PX, "yawRange": list(YAW_RANGE),
                     "pitchRange": list(PITCH_RANGE)}}, indent=1))
    print(f"wrote {out / 'review.json'}: {len(lines)} markings, {len(frames)} goals, {len(fit)} points")


def load_goals(rec: Path):
    path = rec / "pitch" / "goals.json"
    return [g for g in json.loads(path.read_text())["goals"] if g["valid"]] if path.exists() else None


# Starting guess for the night game (hand-read; see main). Kept here so the
# regression fixture reproduces the same fit.
START_POSE = [0.0, -31.5, 1.9, float(np.radians(-4)), 0.0, 0.0, 100.0, 59.0, 1.0, 0.0, 0.0]
# Camera heights main tries START_POSE at when no start is given. The fit
# only converges from a start near the true height, and "near" is narrow
# and uneven: on rec7's panorama from the app (camera 6.4 m up) the starts
# at 5.0 and 6.0 m both ran off and only 5.5 m found the pitch, so with
# whole metres the 10 m start's wrong fit won (106.7 x 63.9 m, the far
# touchline drawn through the middle of the pitch). Half metres through the
# heights mounts are at; quarter metres found nothing more on nine panoramas
# (rec3-rec7), and other camera distances only added wrong fits that score
# well. Each fit takes a few seconds.
START_HEIGHTS = (1.9, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0)


def best_start(bg: np.ndarray, pano: Pano, paint: str) -> list[float]:
    """START_POSE at the height in START_HEIGHTS whose lines-only fit lies
    best on the paint (paint_score), among fits of a plausible size. On
    rec7 the 6 m start won by +0.39 to +0.16; on rec6 the 4 m one, closer to
    its tapped fit than the 1.9 m default. The score ranks one panorama's
    fits; it doesn't say a fit is right (wrong fits have scored 0.45-0.56,
    right ones 0.40-0.62), so the pitch check still decides."""
    mask = line_mask(bg, "white" if paint == "auto" else paint)
    field = turf(bg, hue_min=20)
    best = None
    for h in START_HEIGHTS:
        v0 = list(START_POSE)
        v0[2] = h
        pose = fit_pose(mask, pano, v0, verbose=False)
        s = paint_score(mask, pano, pose, field)["score"] if plausible(pose) else None
        print(f"  start {h:4.1f} m up: pitch {pose.L:.1f} x {pose.W:.1f} m, camera {pose.h:.2f} m,"
              f" {'score %+.3f' % s if s is not None else 'implausible'}", flush=True)
        if s is not None and (best is None or s > best[0]):
            best = (s, v0)
    if best is None:
        print("  no start gave a plausible pitch: using START_POSE; give a start pose by hand")
        return list(START_POSE)
    print(f"  starting from {best[1][2]:.1f} m up")
    return best[1]


def pose_json(pose: PitchPose) -> dict:
    return {"cameraXZ": [pose.cx, pose.cz], "heightM": pose.h, "rotRad": pose.rot, "tiltRad": [pose.tx, pose.tz],
            "lengthM": pose.L, "widthM": pose.W, "markingScale": pose.k, "warpDeg": pose.warp_json()}


def pose_from_json(j: dict) -> PitchPose:
    return PitchPose([*j["cameraXZ"], j["heightM"], j["rotRad"], *j["tiltRad"], j["lengthM"], j["widthM"],
                      j["markingScale"], *j.get("warpDeg", [0.0, 0.0])])


def map_pitch(bg: np.ndarray, start: list[float]):
    """The whole mapping from a background panorama: the lines-only fit,
    the goals, and the map corrected with them. Returns (lines pose, goals,
    final pose); final is the lines pose if the goals aren't both valid."""
    pano = Pano()
    mask = line_mask(bg)
    lines = fit_pose(mask, pano, start)
    goals, corrected = detect_goals(bg, mask, pano, lines)
    if all(g["valid"] for g in goals):
        return lines, goals, corrected
    return lines, goals_in(goals, corrected, lines), lines


def key_points(pose: PitchPose, goals: list[dict]) -> dict:
    """Viewing angles (degrees) of points that pin the map down: corners,
    centre spot, penalty spots, and each goal's post bases and crossbar ends."""
    hl, hw = pose.L / 2, pose.W / 2
    pts = {"corner_far_left": ([-hl, hw], 0.0), "corner_far_right": ([hl, hw], 0.0),
           "corner_near_left": ([-hl, -hw], 0.0), "corner_near_right": ([hl, -hw], 0.0),
           "centre_spot": ([0.0, 0.0], 0.0),
           "penalty_spot_left": ([-hl + pose.k * PEN_SPOT, 0.0], 0.0),
           "penalty_spot_right": ([hl - pose.k * PEN_SPOT, 0.0], 0.0)}
    for g in goals:
        side = "left" if g["side"] < 0 else "right"
        for zname, dz in (("a", -g["width"] / 2), ("b", g["width"] / 2)):
            pts[f"goal_{side}_post_{zname}_base"] = ([g["x"], g["z"] + dz], 0.0)
            pts[f"goal_{side}_post_{zname}_top"] = ([g["x"], g["z"] + dz], g["height"])
    return {k: [round(float(v), 4) for v in pose.angles3(np.array([xz]), [h])[0]] for k, (xz, h) in pts.items()}


def save_fixture(rec: Path, dest: Path) -> None:
    """Freezes the current, checked mapping as a regression fixture: the
    background panorama it starts from, the starting guess, and the results
    (lines-only fit, goals, final map, key points' angles). Footage shows
    people: keep fixtures out of git (footage/ is ignored)."""
    out = rec / "pitch"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "background.png").write_bytes((out / "background.png").read_bytes())
    final = load_pose(rec)
    goals = json.loads((out / "goals.json").read_text())["goals"]
    expected = {
        "startPose": START_POSE,
        "linesOnly": json.loads((out / "pitch_lines_only.json").read_text()),
        "final": pose_json(final),
        "goals": goals,
        "keyPointsDeg": key_points(final, goals),
        "source": str(rec), "checkedBy": "eye, 2026-10-15: lines and both goals on the paint/posts",
    }
    (dest / "expected.json").write_text(json.dumps(expected, indent=1))
    print(f"fixture saved to {dest}: background.png, expected.json ({len(expected['keyPointsDeg'])} key points)")


PAINT_TOL_PX = 4.0  # a model line point this close to detected paint is on it
PAINT_MIN_PX = 2000  # a colour with fewer line pixels than this isn't tried
PAINT_TIE = 0.8     # runner-up scoring this share of the best: too close to choose
PAINT_WEAK = 0.15   # best score under this: no colour fits well
# Football pitches, adult (90-120 x 45-90 m) down to small-sided youth ones; a
# fit outside this has stretched onto noise and can't win.
PLAUSIBLE_L, PLAUSIBLE_W, PLAUSIBLE_H = (45.0, 125.0), (25.0, 95.0), (0.5, 10.0)


def plausible(pose: PitchPose) -> bool:
    return bool(PLAUSIBLE_L[0] <= pose.L <= PLAUSIBLE_L[1] and PLAUSIBLE_W[0] <= pose.W <= PLAUSIBLE_W[1]
                and pose.W < pose.L and PLAUSIBLE_H[0] <= pose.h <= PLAUSIBLE_H[1])


def paint_score(mask: np.ndarray, pano: Pano, pose: PitchPose, field: np.ndarray, only=None) -> dict:
    """How well a fitted football pitch lies on `mask`: the share of its line
    points within PAINT_TOL_PX of paint ("onPaint"; points off the panorama
    count as off paint), less the share a mask this dense would cover by
    chance ("chance": its pixels grown by the tolerance, over `field`, the turf). The
    difference ("score") stops a noisy mask from winning by covering
    everything."""
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    ang = pose.angles(pitch_lines(pose.L, pose.W, pose.k, only=only))
    x, y = pano.to_px(ang[:, 0], ang[:, 1])
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    on = np.zeros(len(x), bool)
    on[ok] = dist[y[ok].astype(int), x[ok].astype(int)] <= PAINT_TOL_PX
    chance = float((dist <= PAINT_TOL_PX)[field].mean())
    return {"onPaint": round(float(on.mean()), 3), "chance": round(chance, 3),
            "score": round(float(on.mean()) - chance, 3)}


PAINT_SAMPLE_PX = 6.0  # paint is sampled this close to the fitted near markings
PAINT_WARM_DB = 1.0    # paint this much yellower than the turf (Lab b*) is a colour, not white ...
PAINT_COOL_DB = -1.0   # ... and this much less yellow is white (or blue); between: can't tell


def measure_paint(bg: np.ndarray, pano: Pano, pose: PitchPose) -> dict | None:
    """The paint's colour on the fitted near touchline, halfway line and
    centre circle: the median Lab difference between line pixels there
    (found by any colour's line finder) and the turf around them. Under
    floodlights the line finders overlap (the white one catches pale far
    yellow paint, the yellow one floodlit white lines), but the paint's
    own colour against the turf still differs: white paint is less yellow
    than yellow-green turf (b* -10 and -12 on the 2026-10-14 and -21
    fields), yellow paint more (+3 on 2026-10-28)."""
    anyline = np.zeros(bg.shape[:2], bool)
    for c in ("white", *PAINTS):
        anyline |= line_mask(bg, c) > 0
    ang = pose.angles(pitch_lines(pose.L, pose.W, pose.k, step=0.25, only=STAGES[0][0]))
    x, y = pano.to_px(ang[:, 0], ang[:, 1])
    ok = np.isfinite(x) & (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    model = np.zeros(bg.shape[:2], np.uint8)
    model[y[ok].astype(int), x[ok].astype(int)] = 1
    sel = (cv2.distanceTransform(1 - model, cv2.DIST_L2, 5) <= PAINT_SAMPLE_PX) & anyline
    if sel.sum() < 200:
        return None
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)
    d = lab.astype(np.float32)[sel] - cv2.medianBlur(lab, 31).astype(np.float32)[sel]
    dL, da, db = (float(v) for v in np.median(d, axis=0))
    return {"pixels": int(sel.sum()), "dL": dL, "da": da, "db": db,
            "angleDeg": round(float(np.degrees(np.arctan2(db, da))), 1)}


def classify_paint(m: dict) -> str | None:
    """A paint colour from measure_paint's colour against the turf, or None
    when it is too close to the turf's own to tell. Only white and yellow
    have been seen; the other bounds are from the colour wheel."""
    if m["db"] >= PAINT_WARM_DB:
        return "yellow" if m["angleDeg"] >= 65 else "orange" if m["angleDeg"] >= 30 else "red"
    if m["db"] <= PAINT_COOL_DB:
        return "blue" if m["db"] <= -15 and m["dL"] < 8 else "white"
    return "red" if m["da"] >= 6 else None


def choose_paint(bg: np.ndarray, pano: Pano, v0) -> tuple[str, PitchPose, dict]:
    """Picks the paint colour (white or one in PAINTS) and fits the pitch.

    First, where the lines are: the pitch is fitted with each colour's
    line finder from the same start, and the fit that lies best on its own
    paint (paint_score), among fits of a plausible size, gives the
    position. Under floodlights the finders overlap, so that fit's colour
    isn't the answer (it was white for the yellow-lined 2026-10-28 game);
    the colour is measured on the paint under its near markings instead
    (measure_paint). The pitch is then refitted with that colour's finder;
    if that fit comes out implausible (far markings too faint to find), the
    position fit is kept and the far end needs tapped keypoints. Exits
    without choosing when the paint is too close to the turf's colour to
    tell: write pitch/paint.json by hand."""
    results = {}
    field = turf(bg, hue_min=20)
    for paint in ("white", *PAINTS):
        mask = line_mask(bg, paint)
        n = int((mask > 0).sum())
        if n < PAINT_MIN_PX:
            print(f"{paint}: {n} line pixels, not tried", flush=True)
            results[paint] = {"linePixels": n, "score": None}
            continue
        print(f"{paint}: {n} line pixels, fitting", flush=True)
        pose = fit_pose(mask, pano, v0)
        r = {"linePixels": n, **paint_score(mask, pano, pose, field), "pose": pose,
             "fit": pose_json(pose), "plausible": plausible(pose)}
        if not r["plausible"]:
            r["score"] = None  # stretched onto noise: not a candidate
        results[paint] = r
    tried = sorted((p for p in results if results[p]["score"] is not None), key=lambda p: -results[p]["score"])
    scores = {p: {k: v for k, v in r.items() if k != "pose"} for p, r in results.items()}
    print("fits (share of the pitch's lines on that colour's paint, less chance):")
    for p, r in results.items():
        if "pose" in r and not r["plausible"]:
            print(f"  {p:7s} rejected: fitted a {r['pose'].L:.1f} x {r['pose'].W:.1f} m pitch,"
                  f" camera {r['pose'].h:.2f} m up ({r['onPaint']:.3f} on paint)")
    for p in tried:
        r = results[p]
        print(f"  {p:7s} {r['score']:+.3f}  ({r['onPaint']:.3f} on paint, {r['chance']:.3f} by chance;"
              f" pitch {r['pose'].L:.1f} x {r['pose'].W:.1f} m)")
    if not tried:
        sys.exit("no colour's lines fit a pitch; write pitch/paint.json and a start pose by hand")
    where = tried[0]
    if results[where]["score"] < PAINT_WEAK:
        print(f"no colour fits well (best {where}, {results[where]['score']:+.3f}): the start pose may be off;"
              f" check overlay.jpg and tap keypoints")
    m = measure_paint(bg, pano, results[where]["pose"])
    if m is None:
        sys.exit(f"too little paint under the {where} fit's near markings to measure its colour;"
                 f" write pitch/paint.json by hand")
    best = classify_paint(m)
    print(f"paint on the {where} fit's near markings, against the turf: L* {m['dL']:+.0f}, a* {m['da']:+.0f},"
          f" b* {m['db']:+.0f} ({m['pixels']} px) -> {best or 'too close to the turf to tell'}")
    scores["measured"] = {**m, "positionFrom": where, "colour": best}
    if best is None:
        sys.exit("the paint's colour is too close to the turf's to tell: write pitch/paint.json by hand")
    pose = results[where]["pose"]
    if best != where:
        first = pose
        pose = fit_pose(line_mask(bg, best), pano, first.vector())
        if not plausible(pose):
            print(f"{best}: the refit stretched to {pose.L:.1f} x {pose.W:.1f} m (far markings too faint to find);"
                  f" keeping the {where} fit: tap keypoints (taps mode) to fit the far end")
            pose = first
    return best, pose, scores


LINE_COLOURS_BGR = {"white": (255, 255, 255), "yellow": (0, 212, 255), "orange": (31, 138, 255),
                    "red": (59, 59, 255), "blue": (255, 123, 59)}


def write_line_overlays(out: Path, bg: np.ndarray) -> None:
    """pitch/lines_<colour>.png for every colour with lines: transparent
    except its line pixels, for the tap page to lay over the panorama."""
    for c in ("white", *PAINTS):
        m = line_mask(bg, c) > 0
        path = out / f"lines_{c}.png"
        if m.sum() < PAINT_MIN_PX:
            path.unlink(missing_ok=True)
            continue
        rgba = np.zeros((*m.shape, 4), np.uint8)
        rgba[m] = (*LINE_COLOURS_BGR[c], 255)
        cv2.imwrite(str(path), rgba)


def save_paint(out: Path, paint: str, scores: dict) -> None:
    """pitch/paint.json for a chosen colour, waiting for confirmation on the
    tap page; a colour confirmed there is kept, with this choice beside it."""
    path = out / "paint.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if old.get("confirmed"):
        old.update(suggested=paint, scores=scores)
        path.write_text(json.dumps(old, indent=1))
        print(f"paint: {old['paint']} (confirmed on the tap page; this run chose {paint})")
        return
    path.write_text(json.dumps({"paint": paint, "chosenBy": "choose_paint", "scores": scores}, indent=1))
    print(f"paint: {paint} -> {path} (confirm it on the tap page)")


def paint_main(rec: Path, start: list[float] | None = None) -> None:
    """Chooses the paint colour for a recording whose pitch is already
    mapped (choose_paint) and writes paint.json and the colours' line
    overlays for the tap page, leaving pitch.json alone."""
    out = rec / "pitch"
    bg = cv2.imread(str(out / "background.png"))
    best, _, scores = choose_paint(bg, Pano(), start or START_POSE)
    write_line_overlays(out, bg)
    save_paint(out, best, scores)


def main(rec: Path, seg: int, start: list[float] | None = None) -> None:
    out = rec / "pitch"
    out.mkdir(exist_ok=True)
    pano = Pano()
    bg_path = out / "background.png"
    if bg_path.exists():
        bg = cv2.imread(str(bg_path))
    else:
        bg = background(rec, seg, pano)
        cv2.imwrite(str(bg_path), bg)
    cv2.imwrite(str(out / "background.jpg"), cv2.resize(bg, (pano.w // 3, pano.h // 3)))
    # Start: on the halfway line (it looks vertical at ~4 deg yaw); the
    # painted centre circle spans ~32 deg and dips 2.5-5.3 deg, which puts
    # its centre ~31 m away with the camera ~1.9 m up; the near touchline
    # passes under the panorama, so it is within ~2 m of the camera.
    paint, pose = paint_colour(rec), None
    if start:
        v0 = start
    else:
        print("no start pose given: trying START_POSE at several camera heights")
        v0 = best_start(bg, pano, paint)
    cv2.imwrite(str(out / "overlay_init.jpg"), cv2.resize(draw(bg, pano, PitchPose(v0)), (pano.w // 3, pano.h // 3)))
    if paint == "auto":
        paint, pose, scores = choose_paint(bg, pano, v0)
        save_paint(out, paint, scores)
    write_line_overlays(out, bg)
    mask = line_mask(bg, paint)
    cv2.imwrite(str(out / "lines.png"), mask)
    cv2.imwrite(str(out / "lines_small.png"), cv2.resize(mask, (pano.w // 3, pano.h // 3), interpolation=cv2.INTER_AREA))
    print(f"panorama {pano.w}x{pano.h}, {paint} line pixels {int((mask > 0).sum())}")
    if pose is None:
        pose = fit_pose(mask, pano, v0)
    cv2.imwrite(str(out / "overlay.jpg"), cv2.resize(draw(bg, pano, pose), (pano.w // 3, pano.h // 3)))
    (out / "pitch.json").write_text(json.dumps({
        "cameraXZ": [pose.cx, pose.cz], "heightM": pose.h, "rotRad": pose.rot,
        "tiltRad": [pose.tx, pose.tz], "lengthM": pose.L, "widthM": pose.W, "markingScale": pose.k,
        "warpDeg": pose.warp_json()}, indent=1))
    place_detections(rec, pose)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "goals":
        goals_main(Path(sys.argv[1]))
    elif len(sys.argv) > 2 and sys.argv[2] == "taps":
        taps_main(Path(sys.argv[1]))
    elif len(sys.argv) > 2 and sys.argv[2] == "review":
        review_main(Path(sys.argv[1]))
    elif len(sys.argv) > 2 and sys.argv[2] == "paint":
        # Optional third argument: a start pose, as for a normal run.
        v = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
        paint_main(Path(sys.argv[1]), v and [*v[:3], float(np.radians(v[3])), *v[4:], *([0.0, 0.0] if len(v) < 11 else [])])
    elif len(sys.argv) > 3 and sys.argv[2] == "fixture":
        save_fixture(Path(sys.argv[1]), Path(sys.argv[3]))
    else:
        # Optional third argument: a starting guess for another field, as
        # comma-separated PitchPose parameters (cx,cz,h,rot_deg,tx,tz,L,W,k).
        start = None
        if len(sys.argv) > 3:
            v = [float(x) for x in sys.argv[3].split(",")]
            start = [*v[:3], float(np.radians(v[3])), *v[4:], *([0.0, 0.0] if len(v) < 11 else [])]
        main(Path(sys.argv[1]), int(sys.argv[2]), start)
