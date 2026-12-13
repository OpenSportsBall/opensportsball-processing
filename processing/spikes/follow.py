#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "scipy>=1.13", "opencv-python-headless>=4.10", "torch>=2.4"]
# ///
"""Phase 0 spike: a players-only follow cam rendered at 1080p.

Run after phase0.py (it reads phase0/report.json for the audio offsets):

    uv run processing/spikes/follow.py footage/rec3 <segment> <start s> <seconds> [play|players] [features]

The clip may run on into the following segments (game_stream).

features: comma-separated, e.g. goalkick,goalframe (see play_targets).
"ball" needs ballclip.py's candidates for the same segment, start and length.
Best so far on the night game, scored against reviewed must-see boxes
(playbench.py, 12 moments since 2026-10-19; 13 before): "play goalkick,goalframe,unsure,ball,goalin,ballhold,roles,kickoff"
with ballwin.py's candidates, roles.py's people and the 50 deg zoom floor
captures 11/12 (12/13) at a 63 deg median width; without the ball ("A",
goalkick,goalframe,unsure) 4/13. Tried and not adopted: lead, nowalk, fastboost, weak, allnear, flow,
lone, gk2, netevent (docs/BACKLOG.md).
Goal positions come from `pitch.py <recording> goals` when it has run.

1. Geometry: the panorama stitcher's cameras (focal length, principal
   point, rotation), scaled to the source resolution, map any direction
   to a pixel in each phone's frame. Estimated once; assumes a rigid mount.
2. Pass A: a low-resolution panorama of the field, background subtraction
   (the mount is fixed, so moving blobs on the turf are players), blob
   positions as yaw/pitch angles.
3. Path: per frame, aim at where play is and zoom to fit it; then smooth
   over seconds (offline, so it can use future frames) and cap the pan
   speed. "play" (default, needs pitch.py's pitch.json): players' feet on
   the pitch, tracked, aim at their speed-weighted centroid (play.py), zoom
   to the spread of the running players. "players": the median of all
   player blobs and their spread.
4. Pass B: a 1920x1080 virtual camera along the path, sampled straight from
   both phones' full-resolution frames. Each pixel comes from one phone:
   the two never capture the same instant (free-running 30 fps clocks,
   opposite rolling shutters), so blending them doubles moving players.
   The switch follows a per-frame seam through the overlap that avoids
   players and places the phones disagree, and sticks between frames.

The stitcher's cameras are refined at 1920 px on matches from frames
across the game (focal lengths, two radial terms, Secondary's rotation),
which roughly halves the alignment error at 4K, then on the painted lines
(refine_lines): the lenses, the ~7 cm between them (parallax on the
ground), and Secondary's rotation from the stretch of the game most
segments agree on. On rec7 that took the paint at the seam from ~2-2.6 to
~0.8 px median at 4K on segments the fit didn't see.

Both passes warp and blend on the GPU (gpu.py: Apple's GPU locally, CUDA
in the cloud), in NV12 from the hardware decoder to the hardware encoder.

Writes <recording>/follow/: follow.mp4, path.json, background.jpg and a
detections overlay. Stays inside one segment for now.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import recpaths  # noqa: E402
import accel  # noqa: E402
import gpu  # noqa: E402
import nvdec  # noqa: E402
import phase0  # noqa: E402
from seam import GpuSeams, Seams, seam_dp  # noqa: E402, F401

FPS = 30
CAL_W = 960            # width the cameras are estimated at (phase0.PREVIEW_W)
REF_W = 1920           # width the camera model is refined and held at
SRC_W, SRC_H = 3840, 2160
OUT_W, OUT_H = 1920, 1080  # the render, unless OSB_RENDER_HEIGHT asks for more (fullgame.py: a 1440p game)
# The encoder's rate for a render of each height (bitrate, cap). 1440p is
# what the upload copy has always asked for: hardware gives ~2/3 of it.
PIECE_RATE = {1080: ("16M", None), 1440: ("45M", "45M")}
PANO_DEG_PER_PX = 0.08  # pass A panorama resolution
# The full-field panorama (aim "pano", or OSB_PANO beside the follow view):
# an 8K sphere's density, where the phones have ~26 px/deg at the centre of
# the frame. PANO_PX_PER_DEG and PANO_BITRATE change them.
PANO_PX_PER_DEG = float(os.environ.get("PANO_PX_PER_DEG", 7680 / 360))
PANO_BITRATE = os.environ.get("PANO_BITRATE", "40M")
WARMUP_S = 20           # background model warm-up before the excerpt
MIN_HFOV, MAX_HFOV = 50.0, 70.0  # below ~55 deg a 1080p view upsamples the 4K source (26 px/deg at a phone's centre)
MARGIN_DEG = 4.0        # framing margin on each side of the players
SMOOTH_S = 1.5          # Gaussian sigma for the path
EDGE_MARGIN_DEG = 2.0   # the view never crosses the canvas's left/right edge (less this: lens fall-off) ...
EDGE_MIN_HFOV = 40.0    # ... it stops there and zooms in instead, down to this (the phones' edges have more px/deg)
MAX_PAN_DEG_S = 20.0    # pan speed cap
SEAM_FEATHER_DEG = 0.3  # detail blend width either side of the seam
TONE_FEATHER_DEG = 6.0  # brightness/colour blend width across the seam
SEAM_LAMBDA = 0.003     # seam stickiness between frames, per column per row
RELEARN_S = 2.0         # after Secondary's footage ends or begins, the background is relearnt for this long ...
RELEARN_RATE = 0.05     # ... at this rate per frame
PLAYER_COST = 3.0       # seam cost on a detected player, per pixel


# --------------------------------------------------------------- geometry

FAR_H = 60.0  # points off the ground (above the horizon) are taken this many camera heights away


class Camera:
    """One phone: world direction (y down) <-> pixel, at a given width.

    Pinhole plus two radial distortion terms. Parameters are held at
    REF_W and scaled to the width asked for.

    World directions are seen from Main's lens. `t` is this phone's lens
    position relative to Main's, in the world frame, in units of the
    camera height (Main's is zero). With a nonzero `t` a direction is
    taken to the point it reaches, the ground (a level plane one camera
    height below, y = 1) or FAR_H heights away above the horizon, and
    looked at from this lens: the phones' lenses sit ~7 cm apart, which
    on rec7 put the paint up to a few pixels apart at 4K (parallax a
    rotation can't absorb). Only the ratio of the offset to the height
    matters, so the stitch doesn't need to know the height.
    """

    def __init__(self, f, cx, cy, k1, k2, R, width=REF_W, *, t=None):
        s = width / REF_W
        self.f, self.cx, self.cy = f * s, cx * s, cy * s
        self.k1, self.k2, self.R = k1, k2, R
        self.t = np.zeros(3) if t is None else np.asarray(t, float)
        self.far_h = FAR_H
        self.w, self.h = width, round(width * 9 / 16)
        self.ref = (f, cx, cy, k1, k2, R)
        # The radial model folds back beyond the image: directions far
        # outside would land inside it. Only trust radii up to the corners.
        corners = np.array([[0, 0], [self.w - 1, 0], [0, self.h - 1], [self.w - 1, self.h - 1]], float)
        c = self._rays(corners)
        self.r2_max = 1.05 * float((c[:, 0] ** 2 + c[:, 1] ** 2).max())

    @classmethod
    def from_stitcher(cls, cam):
        """From an OpenCV CameraParams estimated at CAL_W."""
        K = cam.K().astype(np.float64) * (REF_W / CAL_W)
        return cls(K[0, 0], K[0, 2], K[1, 2], 0.0, 0.0, cam.R.astype(np.float64))

    def at(self, width):
        return Camera(*self.ref, width=width, t=self.t)

    def to_json(self) -> list:
        return [*self.ref[:5], self.R.tolist()]

    def _from_lens(self, d: np.ndarray) -> np.ndarray:
        """Directions from Main's lens -> directions from this one (see the class doc)."""
        u = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        dy = u[..., 1:2]
        dist = np.where(dy > 1 / FAR_H, 1 / np.maximum(dy, 1e-12), FAR_H)
        return u * dist - self.t

    def project(self, d: np.ndarray):
        """World directions (..., 3) -> pixel maps and validity."""
        if self.t.any():
            d = self._from_lens(np.asarray(d, float))
        c = d @ self.R  # R^T d, row-vector form
        z = c[..., 2]
        ok = z > 1e-6
        zz = np.where(ok, z, 1)
        x, y = c[..., 0] / zz, c[..., 1] / zz
        r2 = x * x + y * y
        ok &= r2 < self.r2_max
        g = 1 + self.k1 * r2 + self.k2 * r2 * r2
        px = np.where(ok, self.f * x * g + self.cx, -1)
        py = np.where(ok, self.f * y * g + self.cy, -1)
        ok &= (px >= 0) & (px <= self.w - 1) & (py >= 0) & (py <= self.h - 1)
        return px.astype(np.float32), py.astype(np.float32), ok

    def _rays(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> rays in this camera's frame, (x, y, 1)."""
        xd = (px[:, 0] - self.cx) / self.f
        yd = (px[:, 1] - self.cy) / self.f
        x, y = xd, yd
        for _ in range(8):  # invert the radial model by fixed-point iteration
            r2 = x * x + y * y
            g = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / g, yd / g
        return np.stack([x, y, np.ones_like(x)], -1)

    def unproject(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> world directions (N, 3), from Main's lens."""
        d = self._rays(px) @ self.R.T
        if not self.t.any():
            return d
        # The point the ray from this lens reaches, seen from Main's.
        u = d / np.linalg.norm(d, axis=-1, keepdims=True)
        dy = u[:, 1:2]
        reach = (1 - self.t[1]) / np.maximum(dy, 1e-12)
        dist = np.where((dy > 0) & (reach < FAR_H), reach, FAR_H)
        return self.t + u * dist

    def edge_weight(self, x, y, ok):
        """Feather weight for the detection panorama: distance to the
        nearest image edge."""
        d = np.minimum(np.minimum(x, self.w - 1 - x), np.minimum(y, self.h - 1 - y))
        return np.where(ok, np.clip(d / (0.05 * self.w), 0, 1) ** 2, 0).astype(np.float32)


def match_pairs(pairs):
    """SIFT matches (secondary px, main px) pooled over frame pairs."""
    sift = cv2.SIFT_create(nfeatures=12000)
    out = []
    for m, s in pairs:
        km, dm = sift.detectAndCompute(cv2.cvtColor(m, cv2.COLOR_BGR2GRAY), None)
        ks, ds = sift.detectAndCompute(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), None)
        good = [a for a, b in (x for x in cv2.BFMatcher().knnMatch(ds, dm, k=2) if len(x) == 2)
                if a.distance < 0.7 * b.distance]
        out.append((np.float64([ks[g.queryIdx].pt for g in good]).reshape(-1, 2),
                    np.float64([km[g.trainIdx].pt for g in good]).reshape(-1, 2)))
    return out


def transfer_error(cm: Camera, cs: Camera, ps, pm):
    """Pixel distance in Main between each match and Secondary's point
    carried through the model."""
    x, y, ok = cm.project(cs.unproject(ps))
    e = np.hypot(x - pm[:, 0], y - pm[:, 1])
    return np.where(ok, e, np.inf)


def refine(cm: Camera, cs: Camera, matches, gate=40.0):
    """Least-squares refinement of both focal lengths, radial distortion
    and Secondary's rotation (Main's stays as the world reference), on
    matches the starting model already roughly agrees with."""
    ps = np.concatenate([m[0] for m in matches])
    pm = np.concatenate([m[1] for m in matches])
    keep = transfer_error(cm, cs, ps, pm) < gate
    ps, pm = ps[keep], pm[keep]
    fm, cxm, cym = cm.ref[:3]
    fs, cxs, cys = cs.ref[:3]
    R0 = cs.R

    def cams(v):
        rs = cv2.Rodrigues(v[6:9])[0] @ R0
        return (Camera(v[0], cxm, cym, v[2], v[4], cm.R),
                Camera(v[1], cxs, cys, v[3], v[5], rs))

    def resid(v):
        a, b = cams(v)
        xm, ym, _ = a.project(b.unproject(ps))
        xs, ys, _ = b.project(a.unproject(pm))
        prior = 20 * np.array([v[2], v[3], v[4], v[5]])  # keep distortion modest
        return np.concatenate([xm - pm[:, 0], ym - pm[:, 1], xs - ps[:, 0], ys - ps[:, 1], prior])

    v0 = np.array([fm, fs, 0, 0, 0, 0, 0, 0, 0], float)
    sol = least_squares(resid, v0, loss="soft_l1", f_scale=2.0, x_scale="jac")
    return cams(sol.x), int(keep.sum())


# ------------------------------------------------- line fit (painted lines)
#
# SIFT matches in the overlap are mostly trees, floodlights and turf texture
# (much of it false), so refine() can leave the painted lines a few pixels
# apart at the seam, worst across the overlap where the phones' frame edges
# are (rec7: 2-3 px median at 4K, up to ~10 on the centre circle). The fit
# below aligns the lines themselves: centrelines of bright paint in each
# phone's background (median over frames, so no players), each phone's
# carried into the other through the model and scored by its distance to
# the nearest paint there. It also fits the lenses' offset (Camera.t),
# which rec7 put at 6.6-6.9 cm across, and gives Secondary its own rotation
# in each sampled segment, because mounts shift: rec7's phones turned
# ~0.4 deg against each other between segments 1 and 6, and a fit on
# either stretch was 0.6 px on its own and ~5.8 px on the other.

LINE_SEGMENTS = 6       # segments sampled across the game (the same ones refine's frames come from)
LINE_BG_FRAMES = 9      # median over this many frames per segment: players move, paint doesn't
LINE_TOPHAT_PX = 31     # at 4K: wider than any line's width, narrower than the gaps between them
LINE_CONTRAST = 25      # paint is at least this much brighter than the turf around it (grey levels)
LINE_TEXTURE = 2.5      # ... and this many times the mean of that brightness-over-surroundings around it
LINE_TEXTURE_PX = 151   # ... over a square this wide at 4K
TURF_HUES = (15, 95)    # a picture's own turf colour is believed when its hue (OpenCV, 0-180) is in here,
TURF_HUE_SPAN = 9       # ... turf being within this of it,
TURF_MIN_SAT = 20       # ... at least this saturated,
TURF_SHARE = 0.5        # ... and when this share of the lower picture's coloured pixels is
LINE_MIN_LEN_PX = 150   # a centreline piece this long (4K) is paint, shorter ones are texture
LINE_POINTS = 8000      # points per phone per segment
LINE_GATE_PX = (25.0, 8.0)  # fit on points within this of paint at 4K, twice, tightening
LINE_MIN_POINTS = 1500  # fewer in a segment's overlap: leave it out
MOUNT_OK_PX = 1.5       # a segment whose lines agree to this median (4K) is on the chosen mount


def phone_backgrounds(rec: Path, devs: dict, report: dict, flip: list[bool], seg: int,
                      width: int = SRC_W, within: tuple[float, float] | None = None
                      ) -> tuple[np.ndarray, np.ndarray] | None:
    """Median frames of Main and Secondary over one segment (each in its
    own image, upright), or None for a segment too short to sample. `within`:
    only between these times of Main's segment (the stretch the mount stood still for)."""
    o = report["segments"][seg]["offsetS"]
    ms, ss = devs["main"]["segments"][seg], devs["secondary"]["segments"][seg]
    dur = min(ms["durationMs"], ss["durationMs"]) / 1000 - abs(o)
    t0, t1 = max(0.0, -o) + 10, max(0.0, -o) + dur - 10
    if within:
        t0, t1 = max(t0, within[0]), min(t1, within[1])
    if dur < 60 or t1 - t0 < 40:
        return None
    out = []
    for key, off, fl in ((ms["objectKey"], 0.0, flip[0]), (ss["objectKey"], o, flip[1])):
        st = [f for f in phase0.grabs([lambda t=t: phase0.frame_at(rec / key, t + off, width, fl)
                                       for t in np.linspace(t0, t1, LINE_BG_FRAMES)]) if f is not None]
        if len(st) < 3:
            return None
        out.append(np.median(np.stack(st), 0).astype(np.uint8))
    return out[0], out[1]


def turf_mask(bg: np.ndarray) -> np.ndarray:
    """1 where the picture is turf: green, or the colour this picture's own turf is. Floodlit turf
    isn't green to the phone (rec8: hue 18-35, where green starts at 30, and half as saturated), so
    the colour most of the lower picture has is taken too, when it is a yellow-green to green."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2]
    grass = (h > 30) & (h < 95) & (sat > 50)
    low = hsv[bg.shape[0] * 2 // 5:].reshape(-1, 3)[::17]
    low = low[(low[:, 2] > 40) & (low[:, 2] < 230) & (low[:, 1] > TURF_MIN_SAT)]
    if len(low) > 1000:
        h0, s0 = float(np.median(low[:, 0])), float(np.median(low[:, 1]))
        near = np.abs(low[:, 0] - h0) <= TURF_HUE_SPAN
        if TURF_HUES[0] <= h0 <= TURF_HUES[1] and near.mean() >= TURF_SHARE:
            grass |= (np.abs(h - h0) <= TURF_HUE_SPAN) & (sat > max(TURF_MIN_SAT, 0.5 * s0)) & (v > 40)
    return grass.astype(np.uint8)


def paint_lines(bg: np.ndarray) -> np.ndarray:
    """Centreline pixels of bright paint on the turf: (N, 2) x, y."""
    s = bg.shape[1] / SRC_W
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    k = max(3, int(LINE_TOPHAT_PX * s) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Brighter than the turf's own grain too: lit from low floodlights the blades glint (rec8's
    # Secondary: a fifth of the picture passes LINE_CONTRAST), where by day the grain is far under it.
    kt = max(3, int(LINE_TEXTURE_PX * s) | 1)
    m = (th > np.maximum(LINE_CONTRAST, LINE_TEXTURE * cv2.blur(th.astype(np.float32), (kt, kt)))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Only on the turf: paint is surrounded by it (not floodlights, kits, sky).
    grass = turf_mask(bg)
    kk = max(3, int(61 * s) | 1)
    m &= cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    skel = np.zeros_like(m)
    el, x = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), m.copy()
    while x.any():  # morphological skeleton: the line's middle, whatever its width
        e = cv2.erode(x, el)
        skel |= x - cv2.dilate(e, el)
        x = e
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(skel, np.ones((3, 3), np.uint8)), connectivity=8)
    long_ = np.zeros(n, bool)
    long_[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= LINE_MIN_LEN_PX * s
    return np.argwhere((skel > 0) & long_[lab])[:, ::-1].astype(float)


class LineData:
    """One segment's paint in both phones, at SRC_W."""

    def __init__(self, seg: int, main_bg: np.ndarray, sec_bg: np.ndarray):
        self.seg = seg
        rng = np.random.default_rng(seg)
        pts, dts = [], []
        for bg in (main_bg, sec_bg):
            p = paint_lines(bg)
            m = np.ones(bg.shape[:2], np.uint8)
            m[p[:, 1].astype(int), p[:, 0].astype(int)] = 0
            dts.append(np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 5), 40.0).astype(np.float32))
            pts.append(p[rng.permutation(len(p))[:LINE_POINTS]])
        self.pm, self.ps = pts
        self.dtm, self.dts = dts


def line_errors(cm: Camera, cs: Camera, d: LineData) -> tuple[np.ndarray, np.ndarray]:
    """Distance (px at SRC_W) from each phone's paint, carried into the
    other phone, to the paint there; NaN where it leaves the other frame."""
    a, b = cm.at(SRC_W), cs.at(SRC_W)
    out = []
    for src, dst, pts, dt in ((a, b, d.pm, d.dts), (b, a, d.ps, d.dtm)):
        if not len(pts):  # no paint found in this phone (a dark stretch): remap refuses an empty map
            out.append(np.empty(0))
            continue
        x, y, ok = dst.project(src.unproject(pts))
        e = cv2.remap(dt, x.reshape(-1, 1), y.reshape(-1, 1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=40.0).ravel()
        out.append(np.where(ok, e, np.nan))
    return out[0], out[1]


def line_median(cm: Camera, cs: Camera, d: LineData) -> tuple[float, int]:
    e = np.concatenate(line_errors(cm, cs, d))
    e = e[np.isfinite(e) & (e < LINE_GATE_PX[0])]
    return (float(np.median(e)) if len(e) else np.inf), len(e)


def refine_lines(cm: Camera, cs: Camera, data: list[LineData]) -> tuple[Camera, Camera, dict]:
    """Both lenses (focal, k1, k2), the lens offset, and Secondary's
    rotation per segment, fitted on the paint; then the one rotation that
    agrees with the most segments. Main stays the world reference."""
    fm, cxm, cym = cm.ref[:3]
    fs, cxs, cys = cs.ref[:3]
    R0, ns = cs.R, len(data)

    def cams(v, i):
        # v: fm, fs, k1m, k1s, k2m, k2s, offset (3, in % of the camera height), then a rotation per segment
        t = 0.01 * v[6:9]
        rs = cv2.Rodrigues(v[9 + 3 * i: 12 + 3 * i])[0] @ R0
        return Camera(v[0], cxm, cym, v[2], v[4], cm.R), Camera(v[1], cxs, cys, v[3], v[5], rs, t=t)

    v = np.r_[fm, fs, cm.k1, cs.k1, cm.k2, cs.k2, 0, 0, 0, np.zeros(3 * ns)]
    for gate in LINE_GATE_PX:
        keep = []
        for i, d in enumerate(data):
            em, es = line_errors(*cams(v, i), d)
            keep.append((em < gate, es < gate))  # NaN compares False: off the other frame

        def resid(x):
            r = []
            for i, (d, (km, ks)) in enumerate(zip(data, keep)):
                sub = LineData.__new__(LineData)
                sub.pm, sub.ps, sub.dtm, sub.dts = d.pm[km], d.ps[ks], d.dtm, d.dts
                em, es = line_errors(*cams(x, i), sub)
                r += [np.nan_to_num(em, nan=40.0), np.nan_to_num(es, nan=40.0)]
            r.append(2 * 20 * x[2:6])  # keep distortion modest (refine's prior, at 4K)
            return np.concatenate(r)

        v = least_squares(resid, v, loss="soft_l1", f_scale=2.0, x_scale="jac", diff_step=1e-3).x

    # One Secondary rotation for the whole game: the segment's whose lines
    # agree with the most other segments (rec7's first segments are on a
    # different mount from the rest).
    table = [[line_median(*cams(np.r_[v[:9], np.tile(v[9 + 3 * i: 12 + 3 * i], ns)], j), d)[0]
              for j, d in enumerate(data)] for i in range(ns)]
    best = min(range(ns), key=lambda i: (-sum(e <= MOUNT_OK_PX for e in table[i]), sum(table[i])))
    a, b = cams(v, best)
    info = {"offsetHeights": [round(float(x), 5) for x in b.t],
            "segments": [d.seg for d in data], "rotationFrom": data[best].seg,
            "medianPx4k": [round(e, 2) for e in table[best]],
            "mountMoved": [d.seg for d, e in zip(data, table[best]) if e > MOUNT_OK_PX]}
    return a, b, info


def direction(yaw, pitch):
    """World direction for yaw (right +) and pitch (down +), radians."""
    return np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                     np.cos(yaw) * np.cos(pitch)], -1)


def view_directions(yaw, pitch, hfov, w, h):
    """Directions through each pixel of a pinhole virtual camera."""
    f = (w / 2) / np.tan(hfov / 2)
    u, v = np.meshgrid((np.arange(w) - w / 2 + 0.5) / f, (np.arange(h) - h / 2 + 0.5) / f)
    z = direction(yaw, pitch)
    x = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    y = np.cross(z, x)
    return u[..., None] * x + v[..., None] * y + z


class Stopwatch:
    """Accumulates wall time per stage: each lap charges the time since the
    previous lap to `name`."""

    def __init__(self):
        self.t = time.perf_counter()
        self.total: dict[str, float] = defaultdict(float)

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.total[name] += now - self.t
        self.t = now

    def report(self, frames: dict[str, int]) -> str:
        lines = []
        for name, sec in self.total.items():
            n = frames.get(name.split(":")[0], 0)
            per = f"{1000 * sec / n:7.1f} ms/frame" if n and ":" in name else ""
            lines.append(f"  {name:22s} {sec:7.1f} s {per}")
        return "\n".join(lines)


# --------------------------------------------------------------- media io

PREROLL_S = 1.0  # decode this much before a seek point and drop it (see frame_stream)


_gpu_scale_ok = True  # until ffmpeg's GPU resizer has failed once in this process


def frame_stream(path: Path, start: float, seconds: float, width: int, fps: float = FPS):
    """Yields raw NV12 frames (flat uint8) at constant `fps`, decoded in
    hardware, as the phone recorded them (no rotation applied).

    Decoding starts PREROLL_S early and drops those frames: right after a
    seek the decoder's first ~0.25-0.5 s is missing and the fps filter
    fills it by repeating one frame (a freeze at the start of every clip,
    and at every segment switch).

    On an NVIDIA GPU a full-size frame is decoded straight into GPU memory
    and stays there (nvdec.py; a gpu.GpuNV12 rather than a flat array:
    gpu.upload_nv12 takes either, np.asarray() copies one down).

    A small picture (pass A's) is resized there by ffmpeg instead
    (accel.gpu_scale_args), so only the small frame crosses to the CPU. If
    that gives nothing, this process goes back to resizing on the CPU."""
    global _gpu_scale_ok
    height = round(width * 9 / 16)
    pre = min(PREROLL_S, start)
    skip = int(round(pre * fps))
    size = width * height * 3 // 2
    direct = nvdec.frames(path, start - pre, seconds + pre, fps, width, height)
    if direct is not None:  # decoded into GPU memory and left there
        sent = 0
        try:
            for frame in itertools.islice(direct, skip, None):
                yield frame
                sent += 1
            return
        except Exception as e:  # the decoder gave up part-way: the pipe carries on from the next frame
            nvdec.give_up(f"decoding {Path(path).name} failed after {sent} frames ({type(e).__name__}: {e})")
        yield from frame_stream(path, start + sent / fps, seconds - sent / fps, width, fps)
        return
    on_gpu = accel.gpu_scale_args(width, height, SRC_W) if _gpu_scale_ok else None
    for decode, scale in ([on_gpu] if on_gpu else []) + [(accel.decode_args(), f"scale={width}:{height}")]:
        proc = subprocess.Popen(
            [accel.ffmpeg(), "-v", "error", "-noautorotate", *decode, "-ss", f"{start - pre:.4f}",
             "-i", str(path), "-t", f"{seconds + pre:.3f}", "-vf", f"fps={fps},{scale}",
             "-f", "rawvideo", "-pix_fmt", "nv12", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            n = 0
            while True:
                buf = bytearray(size)  # writable, so torch can share it without a copy
                if proc.stdout.readinto(buf) < size:
                    break
                n += 1
                if n > skip:
                    yield np.frombuffer(buf, np.uint8)
            try:
                failed = proc.wait(timeout=30) != 0
            except subprocess.TimeoutExpired:
                failed = True
        finally:  # also when the caller stops early
            proc.kill()
            proc.wait()
        # Nothing at all and an error is the resizer failing; nothing and no
        # error is a clip that starts past the file's end.
        if n or not failed or (decode, scale) != on_gpu:
            return
        _gpu_scale_ok = False
        print(f"ffmpeg's GPU resizer gave no frames for {path.name}: resizing on the CPU from here on", flush=True)


HOLD_MAX_S = phase0.HOLD_MAX_S  # a phone with no frame for a moment repeats its nearest one for at most this long


def blank_frame(width: int) -> np.ndarray:
    """A black NV12 frame (flat uint8), for a phone that has no footage."""
    height = round(width * 9 / 16)
    f = np.full(width * height * 3 // 2, 128, np.uint8)
    f[: width * height] = 16
    return f


def piece_runs(pieces: list[dict], t: float, n: int, fps: float) -> list[list]:
    """Splits `n` frames from `t` s into a Main segment into runs that one
    Secondary file covers: [piece (None where no file does), its local
    start s, frames]."""
    runs: list[list] = []
    for i in range(n):
        tm = t + i / fps
        p = next((q for q in pieces if 0 <= tm + q["offsetS"] < q["durationMs"] / 1000 - 0.5 / fps), None)
        if runs and runs[-1][0] is p:
            runs[-1][2] += 1
        else:
            runs.append([p, tm + (p["offsetS"] if p else 0.0), 1])
    return runs


phone_at = phase0.phone_at  # the file one phone has for a moment of a Main segment


def exposure_moment(devs: dict, report: dict, seg: int, start: float, seconds: float):
    """A moment of the clip both phones have a frame for, to match their
    exposure on: ((Main's objectKey, time in that file), (Secondary's, time
    in its file)), or None when Secondary has no footage in the clip. The
    middle of the clip when it can be, else the nearest of a few other
    moments; never the last second of a file."""
    segs = devs["main"]["segments"]
    for frac in (0.5, 0.25, 0.75, 0.1, 0.9, 0.0):
        t, k = start + frac * seconds, seg
        while k < len(segs) and t >= segs[k]["durationMs"] / 1000:
            t, k = t - segs[k]["durationMs"] / 1000, k + 1
        if k >= len(segs):
            continue
        sec = phone_at(devs, report, "secondary", k, t)
        if sec is not None and sec[1] < sec[2] - 1.0 and t < segs[k]["durationMs"] / 1000 - 1.0:
            return (segs[k]["objectKey"], t), sec[:2]
    return None


def game_stream(rec: Path, devs: dict, report: dict, phone: int, seg: int, start: float, seconds: float,
                width: int, fps: float = FPS):
    """Exactly round(seconds * fps) frames of one phone from `start` s into
    segment `seg` on Main's clock, carrying on into the following segments.
    Main's segments are taken as back to back (their durations); each piece
    of Secondary is read at that segment's own audio offset, which jumps at
    switches. Where a phone has no frame for a moment (the offset puts it
    before its segment began, or a file ends early) its nearest frame is
    repeated, so the two phones stay frame-aligned. That is for the frame
    or so lost at a switch: past HOLD_MAX_S of it (Secondary stopped early,
    started late, or has a hole) the frames are blank (blank_frame), which
    no detector finds anything in, and phase0.secondary_missing says which.

    For phones that cut segments at different lengths, phase0.py lists
    every Secondary file overlapping each Main segment (report segments'
    "secondaryPieces"), and Secondary is read from whichever of them has
    each moment, switching files within a Main segment."""
    role = ("main", "secondary")[phone]
    segs_main = devs["main"]["segments"]
    total = int(round(seconds * fps))
    blank, hold = blank_frame(width), int(round(HOLD_MAX_S * fps))
    sent, t, k, last = 0, start, seg, None
    while sent < total:
        if k >= len(segs_main):
            raise SystemExit(f"clip runs past the last segment ({len(segs_main)})")
        dur = segs_main[k]["durationMs"] / 1000
        if t >= dur:  # start beyond this segment: move on
            t, k = t - dur, k + 1
            continue
        n = min(total - sent, int(round((dur - t) * fps)))
        pieces = report["segments"][k].get("secondaryPieces") if phone == 1 else None
        if pieces is not None:
            pending = 0  # frames before any file's first: sent as that first frame
            for p, local, m in piece_runs(pieces, t, n, fps):
                got = 0
                if p is None and m > hold:  # no file for this long: its nearest frame for a moment, then blank
                    for _ in range(pending):
                        yield blank
                    pending = 0
                    for j in range(m):
                        yield last if last is not None and j < hold else blank
                    last = None
                    continue
                if p is not None:
                    frames = frame_stream(rec / p["objectKey"], local, m / fps + 1 / fps, width, fps)
                    for buf in frames:
                        for _ in range(pending):
                            yield buf
                        pending = 0
                        if got >= m:
                            break
                        yield buf
                        last, got = buf, got + 1
                    frames.close()
                while got < m and last is not None:  # no file has this moment: hold the nearest frame
                    yield last
                    got += 1
                pending += m - got
            for _ in range(pending):  # the segment ended before any file began
                yield blank
            sent += n
            t, k = 0.0, k + 1
            continue
        off = 0.0 if phone == 0 else report["segments"][k]["offsetS"]
        local = t + off
        lead = int(round(-local * fps)) if local < 0 else 0
        path = rec / devs[role]["segments"][k]["objectKey"]
        got = 0
        frames = frame_stream(path, max(0.0, local), (n - lead) / fps + 1 / fps, width, fps)
        for buf in frames:
            if got == 0:
                for _ in range(min(lead, n)):  # before this segment began: hold its first frame
                    yield buf
                    got += 1
            if got >= n:
                break
            yield buf
            last, got = buf, got + 1
        frames.close()
        while got < n and last is not None:  # file ended early: hold its last frame
            yield last
            got += 1
        if k != seg and phone == 0:
            print(f"crossed into segment {k} at {sent / fps:.2f} s of the clip", flush=True)
        sent += n
        t, k = 0.0, k + 1


def prefetch(gen, depth: int = 6):
    """Runs a frame generator on its own thread, `depth` frames ahead, so
    reading the decoder's pipe overlaps with GPU work."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()

    def run():
        for item in gen:
            q.put(item)
        q.put(done)

    threading.Thread(target=run, daemon=True).start()
    while (item := q.get()) is not done:
        yield item


class NV12Encoder:
    """H.264 from NV12 frames, in hardware where there is an encoder (accel.py).

    A frame is written by a thread of its own, so the caller renders the
    next one meanwhile: copying a frame from the GPU and writing it down
    the pipe was 100 s of a ten-minute chunk at 1440p with the GPU idle.
    `write` takes the frame as a flat uint8 array or as a tensor still on
    the GPU (copied down in the thread); frames go out in the order given,
    at most QUEUE of them waiting. A failed write is raised by the next
    `write` or by `close`."""

    QUEUE = 8

    def __init__(self, path: Path, w: int, h: int, fps: int = FPS, bitrate: str = "16M", maxrate: str | None = None):
        self.frames: queue.Queue = queue.Queue(self.QUEUE)
        self.error: BaseException | None = None
        self.busy_s = 0.0  # the thread's time copying down and writing
        self.thread = threading.Thread(target=self._run, name="encoder", daemon=True)
        self.proc = subprocess.Popen(
            [accel.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "nv12",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             *accel.h264_args(bitrate, maxrate), *(["-profile:v", "high"] if maxrate else []),
             "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", str(path)],
            stdin=subprocess.PIPE)
        self.thread.start()

    def _run(self) -> None:
        while True:
            frame = self.frames.get()
            if frame is None:
                return
            if self.error is not None:
                continue  # keep taking frames so the caller isn't left waiting on a full queue
            try:
                t0 = time.perf_counter()
                if isinstance(frame, torch.Tensor):
                    frame = frame.cpu().numpy()
                self.proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
                self.busy_s += time.perf_counter() - t0
            except BaseException as e:  # the encoder went away (a full disk, say)
                self.error = e

    def _check(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"the video encoder stopped: {type(self.error).__name__}: {self.error}") from self.error

    def write(self, frame) -> None:
        self._check()
        self.frames.put(frame)

    def close(self) -> None:
        self.frames.put(None)
        self.thread.join()
        try:
            self.proc.stdin.close()
        except OSError as e:
            self.error = self.error or e
        rc = self.proc.wait()
        self._check()
        if rc:
            raise RuntimeError(f"the video encoder exited with {rc}")


LEVEL_MAX_DEG = 20.0   # a mount isn't tipped further than this: a larger turn means a bad reading
LEVEL_AGREE_DEG = 3.0  # the two phones' readings of "down" agree this closely (bench: within 1 deg)


def mount_readings(dev: dict) -> list[dict]:
    """A phone's gravity readings on the mount ({pitchDeg, rollDeg,
    uprightRotationDeg}): the ones taken as its settings locked
    ("settled"); the device's own `orientation` only when it has no
    locks (recordings from before them), since with locks it may be from
    before the phone was on the mount (rec8 Main: 44 deg down, on its
    side; rec9 Secondary: 16 deg down, rolled 11)."""
    locks = [l.get("orientation") for l in dev.get("settingsLocks") or [] if l.get("reason") == "settled"]
    return [o for o in (locks if locks else [dev.get("orientation")])
            if o and o.get("pitchDeg") is not None and o.get("rollDeg") is not None]


def sensed_down(dev: dict) -> np.ndarray | None:
    """Which way is down in this phone's upright frame (x right, y down, z
    forward), from its gravity readings on the mount (mount_readings);
    None without a usable one. Their median (rec9's first was 2 deg off
    the rest). Only readings with the phone the right way up: how an
    upside-down phone's tilt and roll turn into its upright frame hasn't
    been checked."""
    obs = [o for o in mount_readings(dev) if o.get("uprightRotationDeg") == 0]
    if not obs:
        return None
    # pitchDeg < 0 looks down; rollDeg turns the other way to Camera's (as jointfit.rough_rotation).
    p, r = -np.radians([o["pitchDeg"] for o in obs]), -np.radians([o["rollDeg"] for o in obs])
    g = np.median(np.stack([np.sin(r) * np.cos(p), np.cos(r) * np.cos(p), np.sin(p)], -1), axis=0)
    return g / np.linalg.norm(g)


MOUNT_STEP_S = 60.0      # each phone's view is compared this often
MOUNT_W = 960            # ... at this width
MOUNT_MOVED_PX = 15.0    # the view has moved when what it shows has shifted this far (px at 4K, about 0.4 deg)
MOUNT_MIN_MATCHES = 25   # fewer features in common with the stretch's first view: not judged
MOUNT_MIN_S = 120.0      # a stretch shorter than this isn't the mount's position (a phone still in someone's hand)


def segment_starts(devs: dict) -> list[float]:
    """Where each of Main's segments starts, in seconds from its first."""
    return [float(x) for x in np.cumsum([0.0] + [s["durationMs"] / 1000 for s in devs["main"]["segments"]])[:-1]]


def view_shift(ref, cur) -> float | None:
    """How far (px at MOUNT_W) what a phone shows has shifted between two frames' features: the median
    over what both show, which the things that stand still decide. None with too little in common."""
    if ref[1] is None or cur[1] is None or len(ref[0]) < 2 or len(cur[0]) < 2:
        return None
    good = [m[0] for m in cv2.BFMatcher().knnMatch(ref[1], cur[1], k=2)
            if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    if len(good) < MOUNT_MIN_MATCHES:
        return None
    d = np.array([np.subtract(cur[0][g.trainIdx].pt, ref[0][g.queryIdx].pt) for g in good])
    return float(np.hypot(*np.median(d, axis=0)))


def split_stretches(times: list[float], feats: list[dict], end: float) -> list[list[float]]:
    """[from, to] spans (Main's seconds) over which neither phone's view moved: `feats` are each
    time's features per phone ({role: (keypoints, descriptors)}). A view has moved when it is
    MOUNT_MOVED_PX from the stretch's first view and the next look agrees (one look alone is someone
    walking past the lens, or a knock the mount swung back from), or when it has nothing in common
    with the first view and is the same as the next look (the first was from a phone still in
    someone's hand); the stretch ends halfway between the last look that matched and the first
    that didn't."""
    def moved(i, j):
        sh = [view_shift(feats[i][r], feats[j][r]) for r in feats[i]]
        sh = [x for x in sh if x is not None]
        return (max(sh) * SRC_W / MOUNT_W > MOUNT_MOVED_PX) if sh else None

    out, ref, last, start = [], 0, 0, 0.0
    for i in range(1, len(times)):
        m = moved(ref, i)
        if m is False:
            last = i
            continue
        if m is None:  # nothing in common with the stretch's first view: a new view if it lasts
            if i + 1 >= len(times) or moved(i, i + 1) is not False:
                continue
        else:
            nxt = next((j for j in range(i + 1, len(times)) if moved(ref, j) is not None), None)
            if nxt is not None and not moved(ref, nxt):
                continue  # back where it was at the next look
        cut = (times[last] + times[i]) / 2
        out.append([round(start, 1), round(cut, 1)])
        ref, last, start = i, i, cut
    return out + [[round(start, 1), round(end, 1)]]


def mount_stretches(rec: Path, devs: dict, report: dict, flip: list[bool], covered: list[int]) -> list[list[float]]:
    """The spans of the game (Main's seconds from its first segment) over which the mount stood
    still, from a look through each phone every MOUNT_STEP_S. One calibration holds for one of
    them only: rec8's mount was turned 6 deg 6.6 minutes in, the phones not quite together, and
    cameras fitted on frames from both sides of that left the painted lines 20-25 px apart at the
    seam for the whole game."""
    starts, looks = segment_starts(devs), []
    for sg in covered:
        o = report["segments"][sg]["offsetS"]
        ms, ss = devs["main"]["segments"][sg], devs["secondary"]["segments"][sg]
        dur = min(ms["durationMs"], ss["durationMs"]) / 1000 - abs(o)
        for t in np.arange(max(0.0, -o) + 5.0, max(0.0, -o) + dur - 5.0, MOUNT_STEP_S):
            looks.append((starts[sg] + float(t), rec / ms["objectKey"], float(t), rec / ss["objectKey"], float(t + o)))
    if len(looks) < 3:
        return [[0.0, starts[-1] + devs["main"]["segments"][-1]["durationMs"] / 1000]] if starts else []
    sift = cv2.SIFT_create(nfeatures=3000)

    def look(path, t, fl):
        try:
            f = phase0.frame_at(path, t, MOUNT_W, fl)
        except Exception:  # a segment that isn't on this disk
            f = None
        return ((), None) if f is None else sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)

    feats = phase0.grabs([lambda L=L: {"main": look(L[1], L[2], flip[0]), "secondary": look(L[3], L[4], flip[1])}
                          for L in looks])
    last = covered[-1]
    end = starts[last] + devs["main"]["segments"][last]["durationMs"] / 1000
    return split_stretches([L[0] for L in looks], feats, end)


def calibrated_span(rec: Path) -> list[float] | None:
    """[from, to] in Main's seconds that phase0/cameras.json was fitted on, when the mount was found
    to have moved during the game (None otherwise: the cameras are for all of it)."""
    cache = rec / "phase0" / "cameras.json"
    mount = json.loads(cache.read_text()).get("mount") if cache.exists() else None
    return mount["calibratedOn"] if mount and mount.get("moved") else None


def level(cm: Camera, cs: Camera, devs: dict) -> tuple[Camera, Camera, dict | None]:
    """Both cameras turned together so the world's y axis is the phones'
    gravity sensors' "down". The stitcher's frame is level only by its own
    guess: rec8's was tipped 4.6 deg forward, which put the far touchline
    on the pitch panorama's top edge and the far corners beyond it, and
    the lens offset (Camera) takes the ground to be level in this frame.
    Turned by the shortest way, so the middle of the view stays ahead.
    The sensors are good to a degree or so (against the fitted pitch's
    tilt: within 0.5 deg on rec4cal, rec6, rec7 and rec9, 2 deg on rec3
    and rec8); the pitch fit keeps its own tilt for what is left. The
    cameras come back as they were, with None, when no phone has a usable
    reading, the phones disagree, or the turn is too large to believe."""
    downs = {role: cam.R @ g for role, cam in (("main", cm), ("secondary", cs))
             if (g := sensed_down(devs.get(role) or {})) is not None}
    if not downs:
        print("not levelled: no gravity reading from a phone the right way up")
        return cm, cs, None
    v = list(downs.values())
    if len(v) == 2 and (apart := float(np.degrees(np.arccos(np.clip(v[0] @ v[1], -1, 1))))) > LEVEL_AGREE_DEG:
        print(f"not levelled: the phones' gravity readings are {apart:.1f} deg apart")
        return cm, cs, None
    g = np.mean(v, axis=0)
    g /= np.linalg.norm(g)
    axis = np.cross(g, [0.0, 1.0, 0.0])
    turn = float(np.degrees(np.arctan2(np.linalg.norm(axis), g[1])))
    if turn > LEVEL_MAX_DEG:
        print(f"not levelled: the gravity readings are {turn:.1f} deg from the stitch's level")
        return cm, cs, None
    G = cv2.Rodrigues(axis / max(np.linalg.norm(axis), 1e-12) * np.radians(turn))[0] if turn > 1e-9 else np.eye(3)
    info = {"turnDeg": round(turn, 2), "forwardDeg": round(float(np.degrees(np.arcsin(g[2]))), 2),
            "rollDeg": round(float(np.degrees(np.arcsin(-g[0]))), 2), "from": sorted(downs)}
    print(f"levelled to gravity ({', '.join(info['from'])}): the stitch was tipped {info['forwardDeg']:+.1f} deg forward,"
          f" rolled {info['rollDeg']:+.1f}")
    return (Camera(*cm.ref[:5], G @ cm.R, t=G @ cm.t), Camera(*cs.ref[:5], G @ cs.R, t=G @ cs.t), info)


def setup_cameras(rec: Path, report: dict, devs: dict, flip: list[bool]) -> tuple[Camera, Camera]:
    """Main's and Secondary's cameras, for upright frames: the panorama
    stitcher on segment 0, levelled to the phones' gravity sensors
    (level), refined at REF_W on matches from frames across the game, then
    on the painted lines (refine_lines). Cached in phase0/cameras.json
    (delete it to recompute; files from before the line fit have no lens
    offset and load as before, and ones from before the levelling stay in
    the stitcher's frame)."""
    cache = rec / "phase0" / "cameras.json"
    if cache.exists():
        j = json.loads(cache.read_text())
        t = (j.get("lineFit") or {}).get("offsetHeights")
        return (Camera(*j["main"][:5], np.array(j["main"][5])),
                Camera(*j["secondary"][:5], np.array(j["secondary"][5]), t=t))
    # From segments that have both phones: the one phase0 calibrated on
    # (segment 0 unless Secondary started late), and for the refinement the
    # ones Secondary has all of (it may have stopped early).
    cal = report.get("calibrationSegment", 0)
    covered = phase0.covered_segments(json.loads((rec / "manifest.json").read_text()), report)
    # One calibration is for one position of the mount: the longest stretch it stood still for.
    starts = segment_starts(devs)
    stretches = mount_stretches(rec, devs, report, flip, covered or [cal])
    a, b = max(stretches, key=lambda x: x[1] - x[0]) if stretches else (0.0, np.inf)
    # A short stretch (a phone still in someone's hand at the start: phase0's calibrationFromS is
    # for that) isn't a moved mount: the calibration goes on as it always has.
    moved = sum(x[1] - x[0] >= MOUNT_MIN_S for x in stretches) > 1

    def inside(sg: int) -> tuple[float, float]:
        """The part of Main's segment `sg` (its own seconds) in the chosen stretch, a margin in."""
        return a - starts[sg] + MOUNT_STEP_S / 2, b - starts[sg] - MOUNT_STEP_S / 2

    if moved:
        others = [x for x in stretches if x != [a, b] and x[1] - x[0] >= MOUNT_MIN_S]
        print(f"the mount moved during the game: still for {', '.join(f'{x[0]:.0f}-{x[1]:.0f} s' for x in stretches)};"
              f" the cameras are fitted on {a:.0f}-{b:.0f} s")
        if others:
            print("WARNING: the cameras don't fit " + ", ".join(f"{x[0]:.0f}-{x[1]:.0f} s" for x in others)
                  + " of the game: the mount stood differently then")
        def room(sg: int) -> float:  # seconds of segment `sg` in the stretch
            return min(inside(sg)[1], devs["main"]["segments"][sg]["durationMs"] / 1000) - max(0.0, inside(sg)[0])

        covered = [sg for sg in covered if room(sg) >= 60] or covered
    def stitch_on(sg: int):
        """The stitcher on frame pairs from segment `sg` (phase0.calibrate), or (None, None)."""
        so, mo, seco = report["segments"][sg], devs["main"]["segments"][sg], devs["secondary"]["segments"][sg]
        dur = min(mo["durationMs"], seco["durationMs"]) / 1000 - abs(so["offsetS"]) - 1
        t0 = max(0.0, -so["offsetS"]) + 0.5
        t1 = t0 + dur - 0.5
        # The frames phase0 calibrated on: from after both phones settled
        # (before, one may still have been in someone's hand).
        if sg == report.get("calibrationSegment", 0):
            t0 = max(t0, min(report.get("calibrationFromS", t0), t1))
        if moved:
            t0, t1 = max(t0, min(inside(sg)[0], t1)), min(t1, max(inside(sg)[1], t0))
        pairs = phase0.grabs([lambda t=t: (phase0.frames_at(rec / mo["objectKey"], t, 1, FPS, CAL_W, flip[0])[0],
                                           phase0.frames_at(rec / seco["objectKey"], t + so["offsetS"], 1, FPS, CAL_W,
                                                            flip[1])[0])
                              for t in np.linspace(t0, t1, phase0.CALIB_FRAMES)])
        return phase0.calibrate(pairs, phase0.expected_focals(devs["secondary"], devs["main"], CAL_W))

    covered = covered or [cal]
    fit_calls = []
    sampled = sorted({covered[round(x)] for x in np.linspace(0, len(covered) - 1, LINE_SEGMENTS)})
    for sg in sampled:
        o = report["segments"][sg]["offsetS"]
        dur = min(devs["main"]["segments"][sg]["durationMs"], devs["secondary"]["segments"][sg]["durationMs"]) / 1000
        for t in (40.0, 140.0):
            if t + abs(o) + 1 > dur:  # the last segment can be short
                continue
            if moved and not inside(sg)[0] <= t <= inside(sg)[1]:
                continue
            fit_calls.append(lambda sg=sg, t=t, o=o: (
                phase0.frames_at(rec / devs["main"]["segments"][sg]["objectKey"], t, 1, FPS, REF_W, flip[0])[0],
                phase0.frames_at(rec / devs["secondary"]["segments"][sg]["objectKey"], t + o, 1, FPS, REF_W,
                                 flip[1])[0]))
    fit_pairs = phase0.grabs(fit_calls)
    matches = match_pairs(fit_pairs)
    ps = np.concatenate([x[0] for x in matches]); pm = np.concatenate([x[1] for x in matches])
    # Levelled before the refinements: they keep Main as the world reference, and the lens offset
    # fitted on the lines takes the ground to be level in this frame.
    def stitched(sg: int):
        st, info = stitch_on(sg)
        if st is None:
            return None
        cams = st.cameras()  # order [secondary, main]
        cm, cs, levelled = level(Camera.from_stitcher(cams[1]), Camera.from_stitcher(cams[0]), devs)
        e = transfer_error(cm, cs, ps, pm)
        return float(np.median(np.minimum(e, 40.0))), cm, cs, levelled, info, sg

    if moved:
        # The segment phase0 stitched on may be from before the move, and one segment's stitch can be
        # a poor one (rec8's segment 1: focal 451 for 368, the phones 69 deg apart for 79): the
        # stretch's fullest segments are each stitched, and the stitch that carries what both phones
        # see across best is kept.
        tries = [x for x in (stitched(sg) for sg in sorted(covered, key=room, reverse=True)[:3]) if x]
    else:
        tries = [x for x in (stitched(cal),) if x]
    if not tries:
        sys.exit("calibration failed: no frame pair gave a stitch these lenses could have made")
    _, cm, cs, levelled, info, cal = min(tries, key=lambda x: x[0])
    print(f"stitcher: {info['angleBetweenDeg']} deg apart, focal {info['focalPx']} @ {CAL_W}"
          + (f" (segment {cal}, the best of {len(tries)})" if moved else ""))
    before = transfer_error(cm, cs, ps, pm)
    (cm, cs), n = refine(cm, cs, matches)
    after = transfer_error(cm, cs, ps, pm)
    near = before < 40
    if n == 0:  # the stitch is wrong: nothing the phones both see lands where it puts it
        sys.exit("calibration failed: no matches between the phones agree with the stitch")
    print(f"refined on {n} matches: median error {2 * np.median(before[near]):.1f} ->"
          f" {2 * np.median(after[near]):.1f} px at 4K; k1 {cm.k1:.4f}/{cs.k1:.4f}")

    data = []
    for sg in sampled:
        bgs = phone_backgrounds(rec, devs, report, flip, sg, within=inside(sg) if moved else None)
        if bgs is None:
            continue
        d = LineData(sg, *bgs)
        err, n = line_median(cm, cs, d)
        print(f"segment {sg}: {n} paint points in the overlap, {err:.2f} px median at 4K after refine")
        if n >= LINE_MIN_POINTS:
            data.append(d)
    out = {"main": cm.to_json(), "secondary": cs.to_json()}
    if len(data) >= 2:
        cm, cs, info = refine_lines(cm, cs, data)
        out = {"main": cm.to_json(), "secondary": cs.to_json(), "lineFit": info}
        print(f"line fit: lenses {100 * np.linalg.norm(cs.t):.2f}% of the camera height apart,"
              f" focal {cm.f:.1f}/{cs.f:.1f} @ {REF_W}, Secondary's rotation from segment {info['rotationFrom']};"
              f" paint {info['medianPx4k']} px median at 4K in segments {info['segments']}")
        if info["mountMoved"]:
            print(f"WARNING: the mount moved: segments {info['mountMoved']} don't line up with this calibration")
    else:
        print("line fit skipped: too little paint in the overlap")
    if levelled:
        out["levelled"] = levelled
    if stretches:
        out["mount"] = {"stretches": stretches, "calibratedOn": [a, b], "moved": moved}
    cache.write_text(json.dumps(out))
    return cm, cs


AIM_UP = 0.1             # the aim point (on the grass) sits this fraction of the view below centre
LULL_RUNNERS = 1         # at most this many running players: play has stopped
LULL_MIN_S = 1.0         # ... for at least this long
LULL_RUN_SPEED = 0.0     # m/s a player must exceed to count as running for a lull only (0: play.RUN_SPEED)
HOLD_BACK_S = 1.0        # in a lull, hold the aim from this long before it began
STILL_SPEED = 1.0        # m/s: a restart taker stands about still
TAKER_ALONE_M = 12.0     # ... this far from everyone else (goal kicks, corners)
THROW_ALONE_M = 4.0      # throw-ins happen closer to other players
RESTART_MAX_HFOV = 95.0  # a restart may need a wider view: taker and receivers
THROW_NEAR_PLAY_M = 20.0  # a throw-in taker stands this near (along the line) where play just was; a corner taker
RESTART_BALL_S = 5.0      # ... at that end. Where play was: the ball seen this recently before the lull, else the held hotspot
LOITER_SEG_M = 4.0       # stretches along each touchline and goal line, for finding where non-players stand:
LOITER_IN_M = 0.5        # ... outside the line or less than this inside it
LOITER_IN_FAR_M = 2.0    # ... on the far touchline (feet there are placed 1-2 m off in depth)
LOITER_FRAC = 0.10       # ... occupied this often: subs, bench, spectators


HOT_WINDOW_S = 0.5      # pool players this long either side of a frame
HOT_BANDWIDTH_M = 10.0  # how far one running player's pull reaches
HOT_SWITCH = 1.5        # another spot must be this much stronger to move to it
HOT_PERSIST_S = 0.7     # ... for this long
TRACK_SMOOTH_S = 0.5    # position smoothing before velocity (far-side jitter)
WALK_SPEED = 2.0        # "nowalk": slower than this (standing, walking) weighs nothing
FAST_SPEED = 4.0        # "fastboost": above this (a firm run) ...
FAST_GAIN = 2.0         # ... each further m/s adds this much extra weight (3x the slope)


FIELD_MARGIN_M = 3.0  # pass A keeps blobs whose feet are this far outside the lines (a throw-in taker's run-up)


def pitch_field(rec: Path, YY: np.ndarray, PP: np.ndarray) -> np.ndarray | None:
    """Where the pitch is in pass A's panorama, from the fitted pitch
    (pitch.json): the pixels whose rays meet the ground within
    FIELD_MARGIN_M of the lines. None without a fitted pitch.

    Pass A used to take the pitch to be the largest green area of the
    learnt background. Under floodlights most of the turf is too dark or
    too pale to pass as green: in a night game that left a patch by the
    camera, and a median of one player a frame where twenty were playing."""
    import pitch as P

    try:
        pose = P.load_pose(rec)
    except (FileNotFoundError, KeyError):
        return None
    at = pose.to_pitch(np.degrees(YY), np.degrees(PP))
    with np.errstate(invalid="ignore"):
        return ((np.abs(at[..., 0]) <= pose.L / 2 + FIELD_MARGIN_M)
                & (np.abs(at[..., 1]) <= pose.W / 2 + FIELD_MARGIN_M)).astype(np.uint8)


def hot_weights(speed, features=()):
    """Speed weights for the hotspot: linear in speed, 0.5..8 m/s, so
    several moving players outweigh one sprinter. "nowalk" zeroes players
    below WALK_SPEED; "fastboost" steepens the slope above FAST_SPEED."""
    s = np.clip(speed, 0.0, 8.0)
    w = np.maximum(s, 0.5)
    if "fastboost" in features:
        w = w + FAST_GAIN * np.maximum(0.0, s - FAST_SPEED)
    if "nowalk" in features:
        w = np.where(s < WALK_SPEED, 0.0, w)
    return w


def hotspots(pos, vel, fps, features=()):
    """Per frame, where running is most concentrated: players pooled over
    +-HOT_WINDOW_S, weighted by speed, smoothed with a Gaussian of
    HOT_BANDWIDTH_M; the peak is found by mean shift. The camera stays with
    the previous frame's peak unless another is HOT_SWITCH times stronger,
    for HOT_PERSIST_S, so a lone runner elsewhere can't make it hop."""
    import play

    n = len(pos)
    k = int(HOT_WINDOW_S * fps)
    h2 = 2 * HOT_BANDWIDTH_M ** 2
    spots = np.full((n, 2), np.nan)
    cur, challenger, streak = None, None, 0
    persist = int(HOT_PERSIST_S * fps)
    for i in range(n):
        xs = [pos[j] for j in range(max(0, i - k), min(n, i + k + 1)) if len(pos[j])]
        vs = [vel[j] for j in range(max(0, i - k), min(n, i + k + 1)) if len(vel[j])]
        if not xs:
            spots[i] = cur if cur is not None else np.nan
            continue
        x = np.vstack(xs)
        w = hot_weights(np.hypot(*np.vstack(vs).T), features)
        if w.sum() <= 0:  # nobody counts (everyone walking): stay put
            spots[i] = cur if cur is not None else np.nan
            continue

        def density(p):
            return float((w * np.exp(-((x - p) ** 2).sum(1) / h2)).sum())

        x0, x1 = np.ascontiguousarray(x[:, 0]), np.ascontiguousarray(x[:, 1])

        def climb(starts):
            """Mean shift from each start (rows) to its peak. All the
            starts take each step together: a climb is some thirty small
            array operations, and six climbs a frame over a busy ten
            minutes was most of a minute of calling them one by one."""
            p = np.array(starts, float)
            going = np.arange(len(p))
            for _ in range(20):
                if not len(going):
                    break
                at = p[going]
                dx, dz = x0[None] - at[:, :1], x1[None] - at[:, 1:]
                g = w * np.exp(-(dx * dx + dz * dz) / h2)
                total = g.sum(1)
                near = total >= 1e-9  # nothing weighted within reach: stay
                going, g, total = going[near], g[near], total[near]
                q = np.stack([(g * x0).sum(1), (g * x1).sum(1)], 1) / total[:, None]
                step = np.hypot(q[:, 0] - p[going, 0], q[:, 1] - p[going, 1])
                p[going] = q
                going = going[step >= 0.05]
            return p

        # Candidate peaks: from where we are, and from the fastest runners.
        fast = x[np.argsort(-w)[:5]]
        peaks = climb(fast if cur is None else np.vstack([fast, cur]))
        best = max(list(peaks[:len(fast)]), key=density)
        if cur is None:
            cur = best
        else:
            cur = peaks[-1]
            if density(best) > HOT_SWITCH * density(cur) and np.hypot(*(best - cur)) > HOT_BANDWIDTH_M:
                # A different, stronger spot: move only if it stays stronger.
                same = challenger is not None and np.hypot(*(best - challenger)) < HOT_BANDWIDTH_M
                streak = streak + 1 if same else 1
                challenger = best
                if streak >= persist:
                    cur, challenger, streak = best, None, 0
            else:
                challenger, streak = None, 0
        spots[i] = cur
    return spots


def loiter_band(x, z, pose):
    """The line nearest (x, z) and the LOITER_SEG_M stretch of it, if (x, z)
    is in that line's loiter band (outside it, or less than LOITER_IN_M inside;
    LOITER_IN_FAR_M on the far touchline); else None."""
    hl, hw = pose.L / 2, pose.W / 2
    inward = {"near": z + hw, "far": hw - z, "left": x + hl, "right": hl - x}
    line = min(inward, key=inward.get)
    if inward[line] >= (LOITER_IN_FAR_M if line == "far" else LOITER_IN_M):
        return None
    along = x if line in ("near", "far") else z
    return line, int(np.floor(along / LOITER_SEG_M))


def loiter_cells(frames_xz, pose):
    """Stretches of the touchlines and goal lines whose loiter band someone
    occupies in at least LOITER_FRAC of the frames: where subs, the bench and
    spectators stand, not where play goes. Widened by one stretch either way
    along the line (never inward). Returns is_loiter(x, z)."""
    counts: dict[tuple[str, int], int] = {}
    for xz in frames_xz:
        for c in {loiter_band(x, z, pose) for x, z in xz} - {None}:
            counts[c] = counts.get(c, 0) + 1
    busy = {c for c, n in counts.items() if n >= LOITER_FRAC * len(frames_xz)}
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    print("loiter: busiest stretches", [(line, seg * LOITER_SEG_M, round(n / len(frames_xz), 2))
                                        for (line, seg), n in top])
    stretches = {(line, seg + d) for line, seg in busy for d in (-1, 0, 1)}

    def is_loiter(x, z):
        return loiter_band(x, z, pose) in stretches
    is_loiter.stretches = stretches
    return is_loiter


def restart_taker(pos, vel, pose, play=None):
    """During a lull: a still player alone in a goal area, near a corner, or
    on a touchline. With `play` (where play just was), a throw-in taker must
    be within THROW_NEAR_PLAY_M of it along the line, a corner taker at its
    end, and a goal-kick taker at its end with play within GK_NEAR_GOAL_M of
    that goal line. Returns (kind, position) or None."""
    import pitch as P

    if len(pos) < 3:
        return None
    speed = np.hypot(*vel.T)
    hl, hw = pose.L / 2, pose.W / 2
    goal_x = hl - pose.k * P.GOAL_DEPTH - 3.0
    goal_z = pose.k * P.GOAL_HALF + 3.0
    best = None
    for j, (x, z) in enumerate(pos):
        if speed[j] > STILL_SPEED:
            continue
        others = np.delete(pos, j, axis=0)
        alone = np.hypot(*(others - pos[j]).T).min()
        if abs(x) >= goal_x and abs(z) <= goal_z and alone >= TAKER_ALONE_M:
            if play is not None and (np.sign(x) != np.sign(play[0]) or hl - abs(play[0]) > GK_NEAR_GOAL_M):
                continue  # an idle keeper: play wasn't near this goal
            kind = "goal kick"
        elif abs(x) >= hl - 4 and abs(z) >= hw - 4 and alone >= TAKER_ALONE_M:
            if play is not None and np.sign(x) != np.sign(play[0]):
                continue
            kind = "corner"
        elif abs(z) >= hw - 1.5 and alone >= THROW_ALONE_M:
            if play is not None and abs(x - play[0]) > THROW_NEAR_PLAY_M:
                continue
            kind = "throw-in"
        else:
            continue
        if best is None or alone > best[2]:
            best = (kind, pos[j], alone)
    return None if best is None else (best[0], best[1])


GK_RECENT_S = 15.0       # goal kick: play was near that goal this recently
GK_NEAR_GOAL_M = 30.0    # ... meaning the hotspot within this of the goal line
GK_ALONE_M = 15.0        # the taker is this far from everyone
GK_GROUP_M = 20.0        # the others' median is at least this far away
GK_STILL = 2.0           # m/s: the taker stands about still
GK_ZONE_EXTRA_M = 5.0    # zone: the penalty area plus this (keepers place the ball, walk back)
GK_WINDOW_S = 1.0        # the pattern shows in GK_MIN_FRAC of the frames within +-this
GK_MIN_FRAC = 0.3        # (a keeper 50 m away is only tracked on and off)
GK_FOLLOW_S = 2.0        # keep the framing this long after play resumes (the kick's flight)
GK_RESUME_RUNNERS = 3    # play has resumed when this many run...
GK_RESUME_S = 0.5        # ... for this long
GK_MAX_S = 12.0          # a restart framing lasts at most this long
GK_BALL_FAR_M = 25.0     # a tracked ball this far from that goal neither starts nor keeps a goal-kick framing
GK_HOT_FAR_M = 35.0      # ... nor does a hotspot this far from it with GK_HOT_FAR_RUNNERS running (play is elsewhere)
GK_HOT_FAR_RUNNERS = 2   # (running averaged over 1 s)
GK_RAW_CONF = 0.5        # a raw ball candidate at least this sure, > GK_BALL_FAR_M from a goal with none within ...
GK_RAW_WINDOW_S = 1.0    # ... in the last this many seconds: no goal kick at that goal (unless a keeper has the ball)
GOAL_ZONE_M = 20.0       # goalframe: players within this of a goal line
GOAL_MIN_PLAYERS = 4     # ... at least this many
GOAL_MAX_HFOV = 75.0     # the union must fit in this
GOAL_RECENT_S = 10.0     # if it doesn't fit, prefer the goal end if play was there this recently
UNSURE_HFOV = ((1, 55.0), (2, 42.0))
SURGE_FRAC = 0.6         # surge: this share of the running players moving the same way along the pitch ...
SURGE_MIN_RUN = 4        # ... with at least this many running: play is at the front of the surge
SURGE_FRONT_M = 5.0      # frame the runners heading the surge's way (keepers excluded) plus this much pitch
                         # ahead of the frontmost; too wide for MAX_HFOV: the rearmost are left out
PEOPLE_VEL_S = 0.5       # peoplesurge: a person's velocity from roles.py frames this far before and after ...
PEOPLE_MATCH_M = 4.0     # ... matched to the nearest person within this
SIDE_ZONE_M = 10.0       # sideline: the hotspot within this of the near touchline ...
SIDE_END_M = 25.0        # ... and this of a goal line: frame everyone in that corner with SIDE_PAD_DEG margin
SIDE_PAD_DEG = 4.0
KO_CENTRE_M = 4.0        # kickoff: a confident ball candidate within this of the centre spot ...
KO_MIN_S = 3.0           # ... for this long (median-filtered over 1 s) with at most KO_RUNNERS running, ...
KO_RUNNERS = 3
KO_WRONG_HALF = 4        # ... and, when roles are known, at most this many players beyond 3 m into the other half
KO_MIN_SIDED = 3
KO_RELEASE_RUNNERS = 4   # the hold ends when this many run, or the hotspot leaves the centre by KO_RELEASE_M
KO_RELEASE_M = 20.0
KO_GONE_S = 2.0          # the ball must have left the centre for this long before the hold can end
KO_NO_GK_S = 8.0         # no goal kick during a kick-off hold or this long after it (the hotspot means nothing then)
KO_HFOV = 60.0           # the view at a kick-off: the centre circle and both teams' fronts
ROLE_MATCH_M = 2.5       # roles: a roles.py person this close to a pass A blob gives it the role
ROLE_KEEPER_BALL_M = 6.0 # ... a goal kick: the keeper in their area with the ball (or nobody else) within this
NET_HOLD_S = 3.0         # netevent: keep that goal in frame this long after its net moved
NET_MIN = 0.05           # ... net change (share of the goal mouth) at least this, and 4 sigma above its usual level
BALL_HOLD_S = 2.0        # ballhold: in a lull, the ball seen this recently is where play stopped ...
BALL_STILL_M = 2.0       # ... and only if it moved less than this in its last second (placed for a restart) ...
BALL_HOLD_STILL = 0.0    # ... when this is 1 (0: hold on any recently seen ball)
BALL_HOLD_NEAR_M = 35.0  # ... frame it with the players within this (the restart's taker and group)
INSIDE_M = 0.0           # players this far outside the lines still count (throw-in takers stand outside)
LONE_SPEED = 5.0         # lone: a runner faster than this, away from the hotspot, may have the ball ...
LONE_MAX_HFOV = 75.0     # ... include them if the view stays within this
GOAL_IN_M = 30.0         # goalin: hotspot within this of a goal line keeps the goal mouth in frame
GK_COOLDOWN_S = 20.0     # gk2: no new goal kick at the same end this soon after one ended
GK_LEAVE_M = 35.0        # gk2: a goal kick framing ends once the hotspot is this far from that goal
GK_GONE_S = 1.5          # gk2: ... or the lone-taker pattern has been absent this long
FLOW_S = 0.5             # flow: aim ahead of the hotspot by the nearby runners' mean velocity x this
FLOW_MAX_M = 6.0         # ... at most this far
WEAK_TRACKED = 13        # weak: fewer players tracked than this (1 s median) ...
WEAK_JUMP_M = 15.0       # ... or the hotspot wanders this far from its +-1 s mean
WEAK_HFOV = (60.0, 80.0) # ... then frame all tracked players, this wide
BALL_MIN_RUN_S = 0.5     # ball: trust the tracked ball only in stretches at least this long
BALL_OFF_PITCH_M = 3.0   # ... and within this of the lines (a lofted ball projects beyond them)  # unsure: with at most N runners near the hotspot, at least this wide
LEAD_S = 1.0             # lead: aim where the hotspot will be this much later (processing is offline)
AHEAD_S = 2.0            # ahead: the ball is tracked again within this long: a weak rule's aim until then is ignored
AHEAD_WEAK = ("lull", "ballhold")              # ... the rules that count as weak
AHEAD_WEAK_HOT = ("hotspot", "unsure")         # ... and with "aheadhot" these too


def ball_track(rec: Path, start: float, T: int, pos, pose, loiter=None) -> np.ndarray:
    """Per follow frame, the match ball on the pitch (x, z) or NaN: the
    fine-tuned detector's candidates for this clip (ballclip.py / ballwin.py)
    through ball.py's filters (usable, static spots dropped) and ballpath.py's
    offline minimum-cost path (the default since 2026-10-19), resampled to
    FPS. OSB_BALL_CHAIN=1 links with ball.py's online chain instead (tracks
    under a speed limit, one chain chosen, gaps up to 1 s bridged). Kept
    only in stretches of at least BALL_MIN_RUN_S, and near the lines."""
    import ball as B

    tag = os.environ.get("OSB_BALL_TAG", "")  # "" prefers ballwin.py's candidates (.win.json) when present
    paths = sorted((recpaths.cache(rec) / "detect").glob(f"ball_*_{start:g}_*{tag}.json"))
    if not tag:
        paths = sorted(paths, key=lambda p_: (not p_.name.endswith(".win.json"), p_.name))
    if not paths:
        raise SystemExit(f"ball: no ballclip.py candidates for start {start:g} s in {rec / 'detect'}")
    data = json.loads(paths[0].read_text())
    bf = data["fps"]
    n = len(data["frames"])
    # Players on the pitch at the candidates' frame rate (for track scoring).
    people = [pos[min(T - 1, int(round(k * FPS / bf)))] for k in range(n)]
    cands = [[d for d in f["detections"] if B.usable(d, pose)] for f in data["frames"]]
    spots = B.static_spots(cands, bf, loiter, pose)
    keep = [[d for d in fr if all(np.hypot(*(np.array(d["xz"]) - s_)) > B.STATIC_RADIUS for s_ in spots)]
            for fr in cands]
    if os.environ.get("OSB_BALL_CHAIN"):  # ball.py's online chain instead of the offline path
        tracks = B.link(keep, bf)
        est, src, _ = B.choose(tracks, people, n, bf)
        how = f"{len(tracks)} tracks; chain"
    else:
        import ballpath
        est, src = ballpath.track(keep, people, n, bf)
        how = f"{len({s_[0] for s_ in src if s_ is not None})} runs; path"
    out = np.full((T, 2), np.nan)
    hl, hw = pose.L / 2 + BALL_OFF_PITCH_M, pose.W / 2 + BALL_OFF_PITCH_M
    for i in range(T):
        k = i * bf / FPS
        a, b = int(np.floor(k)), min(n - 1, int(np.floor(k)) + 1)
        if a >= n or est[a] is None or est[b] is None:
            continue
        w = k - a
        p = (1 - w) * est[a] + w * est[b]
        if abs(p[0]) <= hl and abs(p[1]) <= hw:
            out[i] = p
    # Drop short islands: a lone short track is more likely a false one.
    known = ~np.isnan(out[:, 0])
    i = 0
    while i < T:
        if not known[i]:
            i += 1
            continue
        j = i
        while j < T and known[j]:
            j += 1
        if (j - i) / FPS < BALL_MIN_RUN_S:
            out[i:j] = np.nan
        i = j
    n_det = sum(s_ is not None for s_ in src)
    print(f"ball: {sum(map(len, cands))} on-pitch candidates, {len(spots)} static spots, {how}"
          f" detected in {n_det}/{n} frames; aim at the ball in"
          f" {100 * np.mean(~np.isnan(out[:, 0])):.0f}% of the clip")
    return out


def ball_near_point(rec: Path, start: float, T: int, point, radius_m: float) -> np.ndarray:
    """Per follow frame: a confident, judged ball candidate (the clip's
    ballclip/ballwin file, as ball_track reads it) within radius_m of
    `point` on the pitch. Raw candidates, not the chain: a ball parked
    for a kick-off is exactly what the tracker's static filter removes."""
    tag = os.environ.get("OSB_BALL_TAG", "")
    paths = sorted((recpaths.cache(rec) / "detect").glob(f"ball_*_{start:g}_*{tag}.json"))
    if not tag:
        paths = sorted(paths, key=lambda p_: (not p_.name.endswith(".win.json"), p_.name))
    out = np.zeros(T, bool)
    if not paths:
        return out
    data = json.loads(paths[0].read_text())
    bf, frames = data["fps"], data["frames"]
    for i in range(T):
        k = int(i * bf / FPS)
        if k >= len(frames):
            break
        out[i] = any(d["onPitch"] and d["conf"] >= 0.3 and d.get("judge", 1.0) >= 0.3
                     and np.hypot(*(np.array(d["xz"]) - point)) <= radius_m for d in frames[k]["detections"])
    return out


def ball_seen_far_from(rec: Path, start: float, T: int, point, far_m: float, min_conf: float, window_s: float) -> np.ndarray:
    """Per follow frame: within the last window_s, a raw candidate at least
    min_conf sure (judged >= 0.3, on the pitch) more than far_m from
    `point`, and none within far_m of it."""
    tag = os.environ.get("OSB_BALL_TAG", "")
    paths = sorted((recpaths.cache(rec) / "detect").glob(f"ball_*_{start:g}_*{tag}.json"))
    if not tag:
        paths = sorted(paths, key=lambda p_: (not p_.name.endswith(".win.json"), p_.name))
    out = np.zeros(T, bool)
    if not paths:
        return out
    data = json.loads(paths[0].read_text())
    bf, frames = data["fps"], data["frames"]
    far = np.zeros(len(frames), bool)
    for k, f in enumerate(frames):
        good = [d for d in f["detections"] if d["onPitch"] and d["conf"] >= min_conf and d.get("judge", 1.0) >= 0.3]
        dist = [np.hypot(*(np.array(d["xz"]) - point)) for d in good]
        far[k] = bool(dist) and min(dist) > far_m
    w = int(window_s * bf)
    for i in range(T):
        k = int(i * bf / FPS)
        if k < len(frames):
            out[i] = far[max(0, k - w):k + 1].any()
    return out


def play_targets(rec: Path, dets, extent, start: float = 0.0, features: tuple = ()):
    """Per-frame aim (yaw, pitch) and width from player motion: blob feet
    placed on the pitch, tracked (play.py), aim at the hotspot of running
    (see hotspots), width from the players around it.

    When play stops (a lull: at most LULL_RUNNERS running for LULL_MIN_S),
    hold the aim from just before it rather than drifting to where the
    players wait; and if a restart taker stands alone in a goal area, at a
    corner or on a touchline, frame the taker and the waiting group.

    Optional `features`: "goalkick" (a lone still player in a penalty area
    soon after play was at that end: frame the taker and the group),
    "goalframe" (several players near a goal while the hotspot is
    elsewhere: frame both, and the goal mouth), "unsure" (few runners near
    the hotspot: don't zoom in tight, the ball may be elsewhere), "lead"
    (aim where the hotspot will be LEAD_S later), "ball" (aim at the
    tracked ball where there is one, see ball_track; elsewhere as before),
    "surge" (most running players heading the same way along the pitch:
    frame the runners heading that way, keepers excluded, and a little
    pitch ahead of the frontmost; the rearmost left out if too wide), "peoplesurge" (surge on roles.py's people
    instead of the tracks: needs "roles"; the people detector finds players
    the tracks miss, such as the far side, so the front of a break is
    seen), "sideline" (play in a near-touchline
    corner: frame everyone in that corner, padded, instead of centring the
    hotspot), "nowalk" / "fastboost" (hotspot weights, see hot_weights), "weak"
    (when few players are tracked or the hotspot jumps around, the player
    signal can't be trusted: frame all tracked players, wide, instead of
    the hotspot or a lull hold), "allnear" (always frame everyone near the
    hotspot, not just the runners), "flow" (aim a little ahead of the
    hotspot along the nearby runners' mean velocity), "lone" (a fast runner
    away from the hotspot may have the ball: include them if it fits),
    "goalin" (hotspot within GOAL_IN_M of a goal keeps the goal mouth in
    frame), "roles" (roles.py's people: referees are dropped from the
    players, a keeper in their area with the ball triggers the goal-kick
    framing), "kickoff" (the ball parked at the centre spot with hardly
    anyone running, and with roles both sides in their own halves, is a
    kick-off: hold the centre circle until play moves), "netevent" (flowcands.py's goal-net change: after the net
    moves, keep that goal in frame for NET_HOLD_S), "ballhold" (in a lull,
    stay on where the ball was last seen,
    with the players around it), "gk2" (goal kicks
    end when the hotspot leaves that end or the taker pattern is gone, and
    don't repeat at the same end for GK_COOLDOWN_S) and "ahead" (a frame
    without the ball on lull or ballhold, with the ball tracked again
    within AHEAD_S, drops that aim and goes straight to the ball's;
    "aheadhot": on hotspot or unsure too).

    A feature "NAME=value" (value "a:b" for a pair) overrides a module
    constant for this run, e.g. "WEAK_HFOV=50:70", "LULL_RUNNERS=-1"."""
    import pitch as P
    import play

    pose = P.load_pose(rec)
    y0, y1, p0, p1 = extent
    # Aim only from people inside the lines, and not where people stand
    # around all game long (subs, bench, spectators by the touchline).
    hl, hw = pose.L / 2, pose.W / 2
    # roles: roles.py's people (side, keeper, referee) at the candidate rate,
    # matched to pass A blobs by position; referees are dropped before
    # tracking, keepers are remembered for the goal-kick rule.
    roles_frames = None
    if "roles" in features:
        rp = sorted((recpaths.cache(rec) / "detect").glob(f"roles_*_{start:g}_*.json"))
        if rp:
            rd = json.loads(rp[0].read_text())
            roles_frames, roles_fps = rd["frames"], rd["fps"]
        else:
            print("roles: no roles_*.json for this clip (roles.py)")
    keepers_at = [[] for _ in dets]
    sided_at = [None] * len(dets)  # (A positions, B positions) from roles.py, for the kick-off rule
    n_ref = 0
    inside = []
    for i, fd in enumerate(dets):
        xz = []
        if fd:  # the frame's blobs together: one at a time was half a minute of a busy ten
            a = np.array(fd, float)
            at = pose.to_pitch(np.degrees(a[:, 0]), np.degrees(a[:, 3]))
            ok = ~np.isnan(at[:, 0]) & (np.abs(at[:, 0]) <= hl + INSIDE_M) & (np.abs(at[:, 1]) <= hw + INSIDE_M)
            xz = [(float(x), float(z)) for x, z in at[ok]]
        if roles_frames is not None:
            k = min(len(roles_frames) - 1, int(round(i / FPS * roles_fps)))
            ppl = roles_frames[k]["people"]
            refs = [np.array(q["xz"]) for q in ppl if q["role"] == "referee"]
            keepers_at[i] = [np.array(q["xz"]) for q in ppl if q["role"] == "keeper"]
            sided_at[i] = (np.array([q["xz"] for q in ppl if q["role"] == "A"]).reshape(-1, 2),
                           np.array([q["xz"] for q in ppl if q["role"] == "B"]).reshape(-1, 2))
            if refs and xz:
                p_, r_ = np.array(xz), np.array(refs)
                far = (np.hypot(p_[:, None, 0] - r_[None, :, 0], p_[:, None, 1] - r_[None, :, 1]) > ROLE_MATCH_M).all(1)
                kept = [q for q, f_ in zip(xz, far) if f_]
                n_ref += len(xz) - len(kept)
                xz = kept
        inside.append(xz)
    if roles_frames is not None:
        print(f"roles: {n_ref} referee detections dropped; keeper seen in {sum(bool(k_) for k_ in keepers_at)} frames")
    # peoplesurge: per roles.py frame, the players (no referees or keepers) with a velocity from the
    # nearest person PEOPLE_VEL_S before and after.
    people_pv = None
    if "peoplesurge" in features and roles_frames is not None:
        r = max(1, int(round(PEOPLE_VEL_S * roles_fps)))
        def pts(k_):
            return np.array([q["xz"] for q in roles_frames[k_]["people"]
                             if q["role"] not in ("referee", "keeper")]).reshape(-1, 2)
        people_pv = []
        for k_ in range(len(roles_frames)):
            now_, a_, b_ = pts(k_), pts(max(0, k_ - r)), pts(min(len(roles_frames) - 1, k_ + r))
            dt_ = (min(len(roles_frames) - 1, k_ + r) - max(0, k_ - r)) / roles_fps
            P_, V_ = [], []
            if len(a_) and len(b_) and dt_ > 0:
                for x_ in now_:
                    ia, ib = np.argmin(np.hypot(*(a_ - x_).T)), np.argmin(np.hypot(*(b_ - x_).T))
                    if np.hypot(*(a_[ia] - x_)) < PEOPLE_MATCH_M and np.hypot(*(b_[ib] - x_)) < PEOPLE_MATCH_M:
                        P_.append(x_); V_.append((b_[ib] - a_[ia]) / dt_)
            people_pv.append((np.array(P_).reshape(-1, 2), np.array(V_).reshape(-1, 2)))
        print(f"peoplesurge: {np.mean([len(p_) for p_, _ in people_pv]):.1f} players with a velocity per roles frame")
    loiter = loiter_cells(inside, pose)
    frames, dropped = [], 0
    for xz in inside:
        keep = [(x, z) for x, z in xz if not loiter(x, z)]
        dropped += len(xz) - len(keep)
        frames.append({"detections": [{"cls": "person", "onPitch": True, "xz": [x, z]} for x, z in keep]})
    print(f"play: {sum(map(len, inside))} detections inside the lines; {len(loiter.stretches)} loiter stretches"
          f" drop {dropped} ({100 * dropped / max(1, sum(map(len, inside))):.0f}%)")
    tracks = play.track_players(frames, FPS, TRACK_SMOOTH_S)
    pos, vel = play.per_frame(tracks, len(frames))
    T = len(dets)

    def target(aim_xz, who):
        """Aim at a pitch point; width to cover `who` (pitch points) around it."""
        aim = np.radians(pose.angles(np.asarray(aim_xz)[None])[0])
        yw = np.radians(pose.angles(who)[:, 0])
        lo_, hi_ = np.percentile(yw, [15, 85]) if len(yw) > 2 else (yw.min(), yw.max())
        spread = max(hi_ - aim[0], aim[0] - lo_) * 2 + 2 * np.radians(MARGIN_DEG)
        return aim, spread

    def finish(aim, spread, max_hfov=MAX_HFOV):
        hfov = np.clip(spread, np.radians(MIN_HFOV), np.radians(max_hfov))
        vfov = 2 * np.arctan(np.tan(hfov / 2) * OUT_H / OUT_W)
        return aim[0], aim[1] - AIM_UP * vfov, hfov

    hl, hw = pose.L / 2, pose.W / 2
    # The on-pitch goals from pitch.py's once-per-game detection, else the
    # pitch model's goal-line centres.
    detected = P.load_goals(rec)
    goal_at = {g["side"]: np.array([g["x"], g["z"]]) for g in detected} if detected else {}
    for side in (-1, 1):
        goal_at.setdefault(side, np.array([side * hl, 0.0]))
    print(f"goals: {'detected' if detected else 'from the pitch model'} at "
          f"{[tuple(np.round(goal_at[s_], 1)) for s_ in (-1, 1)]}")

    def span(points, max_hfov):
        """Aim and width to show all `points` (pitch xz), or None if they
        don't fit in max_hfov."""
        ang = np.radians(pose.angles(np.asarray(points)))
        lo_, hi_ = ang[:, 0].min(), ang[:, 0].max()
        spread = hi_ - lo_ + 2 * np.radians(MARGIN_DEG)
        if spread > np.radians(max_hfov):
            return None
        centre = np.radians(pose.angles(np.mean(points, axis=0)[None])[0])
        return finish(np.array([(lo_ + hi_) / 2, centre[1]]), spread, max_hfov)

    tyaw, tpitch, thfov = np.zeros(T), np.zeros(T), np.zeros(T)
    mode = ["hotspot"] * T  # which rule set each frame's aim (play_debug.json)
    running = np.array([(np.hypot(*v.T) > play.RUN_SPEED).sum() if len(v) else 0 for v in vel])
    spots = hotspots(pos, vel, FPS, features)
    ball_at = ball_track(rec, start, T, pos, pose, loiter) if "ball" in features else np.full((T, 2), np.nan)
    has_ball = ~np.isnan(ball_at[:, 0])
    lead = int(LEAD_S * FPS) if "lead" in features else 0
    last = (0.5 * (y0 + y1), 0.5 * (p0 + p1), np.radians(MAX_HFOV))
    near_runners = np.zeros(T)
    for i in range(T):
        j = min(T - 1, i + lead)  # with "lead", the hotspot and players LEAD_S ahead
        if len(pos[j]) >= 2 and not np.isnan(spots[j, 0]):
            # Frame the players around the hotspot (running ones if enough).
            near = np.hypot(*(pos[j] - spots[j]).T) < 2 * HOT_BANDWIDTH_M
            run = near & (np.hypot(*vel[j].T) > play.RUN_SPEED)
            near_runners[i] = run.sum()
            if "allnear" in features:
                who = pos[j][near] if near.sum() >= 2 else pos[j]
            else:
                who = pos[j][run] if run.sum() >= 2 else pos[j][near] if near.sum() >= 2 else pos[j]
            aim_at = spots[j]
            surge_view = None
            if people_pv is not None:
                s_pos, s_vel = people_pv[min(len(people_pv) - 1, int(round(j / FPS * roles_fps)))]
                s_keep = False  # roles.py's keepers are already left out
            else:
                s_pos, s_vel, s_keep = pos[j], vel[j], True
            if ("surge" in features or people_pv is not None) and len(s_vel):
                # Most of the running players heading the same way along the pitch:
                # play is at the front of the surge, not at its densest point.
                sp = np.hypot(*s_vel.T)
                runners = sp > play.RUN_SPEED
                if runners.sum() >= SURGE_MIN_RUN:
                    vx = s_vel[runners, 0]
                    for sgn in (1, -1):
                        same = (sgn * vx > 0.5 * sp[runners])  # mostly along the pitch, this way
                        if same.mean() >= SURGE_FRAC:
                            # The runners heading this way (not everyone: subs on the touchline
                            # and a lone player upfield aren't the surge), front first, plus a
                            # little pitch ahead; drop the rearmost until it fits.
                            field = s_pos[runners][same]
                            if s_keep and keepers_at[j]:
                                keep_ = np.array([all(np.hypot(*(kp - p_)) > ROLE_MATCH_M for kp in keepers_at[j]) for p_ in field])
                                field = field[keep_] if keep_.sum() >= 1 else field
                            field = field[np.argsort(-sgn * field[:, 0])]
                            ahead = np.array([np.clip(field[0, 0] + sgn * SURGE_FRONT_M, -pose.L / 2, pose.L / 2), field[0, 1]])
                            for m_ in range(len(field), 0, -1):
                                surge_view = span(np.vstack([ahead[None], field[:m_]]), MAX_HFOV)
                                if surge_view is not None:
                                    break
                            who = np.vstack([ahead[None], field[:m_]])
                            aim_at = who.mean(0)
                            mode[i] = "surge"
                            break
            if "flow" in features and run.sum() >= 2:
                v = vel[j][run].mean(0) * FLOW_S
                n_v = np.hypot(*v)
                aim_at = spots[j] + v * (min(n_v, FLOW_MAX_M) / max(n_v, 1e-9))
            last = surge_view if surge_view is not None else finish(*target(aim_at, who))
            if "sideline" in features and len(pos[j]):
                # Play on a near sideline corner: frame everyone in that corner
                # (padded) rather than centring on the hotspot.
                hx, hz = aim_at
                if hz < -(pose.W / 2 - SIDE_ZONE_M) and abs(hx) > pose.L / 2 - SIDE_END_M:
                    sx = 1 if hx > 0 else -1
                    corner = pos[j][(pos[j][:, 1] < -(pose.W / 2 - 2 * SIDE_ZONE_M)) & (sx * pos[j][:, 0] > pose.L / 2 - 2 * SIDE_END_M)]
                    if len(corner) >= 2:
                        ang = np.radians(pose.angles(corner))
                        lo_, hi_ = ang[:, 0].min() - np.radians(SIDE_PAD_DEG), ang[:, 0].max() + np.radians(SIDE_PAD_DEG)
                        centre = np.radians(pose.angles(np.mean(corner, axis=0)[None])[0])
                        last = finish(np.array([(lo_ + hi_) / 2, centre[1]]), hi_ - lo_, MAX_HFOV)
                        mode[i] = "sideline"
            # Things the hotspot framing may leave out, if they fit in view.
            extra = []
            if "lone" in features:
                fast = (~near) & (np.hypot(*vel[j].T) > LONE_SPEED)
                extra += list(pos[j][fast])
            if "goalin" in features:
                side = 1 if aim_at[0] > 0 else -1
                if side * (goal_at[side][0] - aim_at[0]) <= GOAL_IN_M:
                    extra.append(goal_at[side])
            if extra:
                fr = span(np.vstack([who, np.array(extra)]), LONE_MAX_HFOV)
                if fr is not None:
                    last = fr
        if has_ball[i]:
            # Frame the ball and the players around it.
            b = ball_at[i]
            near = pos[i][np.hypot(*(pos[i] - b).T) < 2 * HOT_BANDWIDTH_M] if len(pos[i]) else np.zeros((0, 2))
            last = finish(*target(b, np.vstack([b[None], near])))
        tyaw[i], tpitch[i], thfov[i] = last
        # Keep a "surge" or "sideline" set above (it chose this aim); only the ball overrides it.
        mode[i] = "ball" if has_ball[i] else (mode[i] if mode[i] in ("surge", "sideline") else "hotspot")
    if "unsure" in features:
        # Few runners near the hotspot: the evidence is thin, so stay wide.
        n = np.convolve(near_runners, np.ones(int(FPS)) / int(FPS), mode="same")
        widened = 0
        for i in range(T):
            for most, wide in UNSURE_HFOV:
                if n[i] <= most and thfov[i] < np.radians(wide) and not has_ball[i]:
                    vfov_old = 2 * np.arctan(np.tan(thfov[i] / 2) * OUT_H / OUT_W)
                    thfov[i] = np.radians(wide)
                    mode[i] = "unsure"
                    vfov_new = 2 * np.arctan(np.tan(thfov[i] / 2) * OUT_H / OUT_W)
                    tpitch[i] -= AIM_UP * (vfov_new - vfov_old)  # keep the aim point where it was in the view
                    widened += 1
                    break
        print(f"unsure: {widened} frames widened (few runners near the hotspot)")

    # Lulls: few runners for long enough (median-filtered so a lone jogger
    # doesn't break one up).
    lull_running = running if not LULL_RUN_SPEED else np.array(
        [(np.hypot(*v.T) > LULL_RUN_SPEED).sum() if len(v) else 0 for v in vel])
    lull = median_filter((lull_running <= LULL_RUNNERS).astype(np.uint8), int(FPS) | 1) > 0
    events, i = [], 0
    while i < T:
        if not lull[i]:
            i += 1
            continue
        j = i
        while j < T and lull[j]:
            j += 1
        if (j - i) / FPS >= LULL_MIN_S:
            if i == 0:
                # The clip starts in this lull: there's no "before" to hold
                # (frame 0's hotspot has no history), so hold where play
                # starts once it ends. Offline, so we can look ahead.
                k = min(T - 1, j + int(HOLD_BACK_S * FPS))
            else:
                k = max(0, i - int(HOLD_BACK_S * FPS))
            held = (tyaw[k], tpitch[k], thfov[k])
            seen = np.where(has_ball[max(0, i - int(RESTART_BALL_S * FPS)):i])[0]
            play_at = ball_at[max(0, i - int(RESTART_BALL_S * FPS)) + seen[-1]] if len(seen) else spots[k]
            takers = 0
            for f in range(i, j):
                if has_ball[f]:
                    continue  # the ball says where the restart is
                if "ballhold" in features:
                    back = np.where(has_ball[max(0, f - int(BALL_HOLD_S * FPS)):f])[0]
                    still = False
                    if len(back):
                        k_b = max(0, f - int(BALL_HOLD_S * FPS)) + back[-1]
                        b = ball_at[k_b]
                        k_a = max(0, k_b - int(FPS))
                        still = (not BALL_HOLD_STILL) or (has_ball[k_a] and np.hypot(*(b - ball_at[k_a])) < BALL_STILL_M)
                    if still:
                        grp = pos[f][np.hypot(*(pos[f] - b).T) < BALL_HOLD_NEAR_M] if len(pos[f]) else np.zeros((0, 2))
                        fr = span(np.vstack([b[None], grp]), LONE_MAX_HFOV)
                        tyaw[f], tpitch[f], thfov[f] = fr if fr is not None else finish(*target(b, np.vstack([b[None], grp])))
                        mode[f] = "ballhold"
                        continue
                tk = restart_taker(pos[f], vel[f], pose, None if np.isnan(play_at[0]) else play_at)
                if tk is not None:
                    kind, at = tk
                    others = pos[f][np.hypot(*(pos[f] - at).T) > 1.0]
                    group = np.median(others, axis=0)
                    # Aim between taker and the group; cover both.
                    aim, spread = target((at + group) / 2, np.vstack([at[None], others]))
                    tyaw[f], tpitch[f], thfov[f] = finish(aim, spread, RESTART_MAX_HFOV)
                    mode[f] = "restart"
                    takers += 1
                    last_kind = kind
                else:
                    tyaw[f], tpitch[f], thfov[f] = held
                    mode[f] = "lull"
            events.append({"startS": round(start + i / FPS, 2), "endS": round(start + j / FPS, 2),
                           "restartFrames": takers, "restart": last_kind if takers else None})
        i = j
    if "weak" in features:
        n_tracked = median_filter(np.array([len(p_) for p_ in pos]), int(FPS) | 1, mode="nearest")
        w = int(FPS)
        jump = np.zeros(T)
        for i in range(T):
            sp = spots[max(0, i - w):i + w + 1]
            sp = sp[~np.isnan(sp[:, 0])]
            if len(sp):
                jump[i] = np.hypot(*(sp - sp.mean(0)).T).max()
        weak = median_filter(((n_tracked < WEAK_TRACKED) | (jump > WEAK_JUMP_M)).astype(np.uint8),
                             int(FPS) | 1) > 0
        n_weak = 0
        for i in range(T):
            if not weak[i] or len(pos[i]) < 2 or has_ball[i]:
                continue
            ang = np.radians(pose.angles(pos[i]))
            lo_, hi_ = np.percentile(ang[:, 0], [10, 90])
            centre = np.radians(pose.angles(np.median(pos[i], axis=0)[None])[0])
            spread = hi_ - lo_ + 2 * np.radians(MARGIN_DEG)
            tyaw[i], tpitch[i], thfov[i] = finish(np.array([(lo_ + hi_) / 2, centre[1]]),
                                                  max(spread, np.radians(WEAK_HFOV[0])), WEAK_HFOV[1])
            mode[i] = "weak"
            n_weak += 1
        print(f"weak: {n_weak} frames ({100 * n_weak / T:.0f}%) framed on all players")

    def near_goal_recently(i, side, secs, metres):
        a = max(0, i - int(secs * FPS))
        sp = spots[a:i + 1]
        sp = sp[~np.isnan(sp[:, 0])]
        return bool(np.any(np.hypot(*(sp - goal_at[side]).T) <= metres)) if len(sp) else False

    if "kickoff" in features:
        # A kick-off (the start of a half, or after a goal): the ball parked at
        # the centre spot with hardly anyone running, and, with roles known,
        # both sides (nearly) in their own halves. Hold the centre circle from
        # then until play has moved on.
        parked = ball_near_point(rec, start, T, np.zeros(2), KO_CENTRE_M)
        parked = median_filter(parked.astype(np.uint8), int(FPS) | 1) > 0
        sorted_halves = np.ones(T, bool)
        if roles_frames is not None:
            for i in range(T):
                if sided_at[i] is None:
                    continue
                A_, B_ = sided_at[i]
                if len(A_) < KO_MIN_SIDED or len(B_) < KO_MIN_SIDED:
                    continue
                wrong = min((A_[:, 0] > 3).sum() + (B_[:, 0] < -3).sum(), (A_[:, 0] < -3).sum() + (B_[:, 0] > 3).sum())
                sorted_halves[i] = wrong <= KO_WRONG_HALF
            sorted_halves = median_filter(sorted_halves.astype(np.uint8), int(2 * FPS) | 1) > 0
        ko = parked & (running <= KO_RUNNERS) & sorted_halves
        centre = finish(np.radians(pose.angles(np.array([[0.0, 0.0]]))[0]), np.radians(KO_HFOV), KO_HFOV)
        n_ko, i = 0, 0
        while i < T:
            if not ko[i]:
                i += 1
                continue
            j = i
            while j < T and ko[j]:
                j += 1
            if (j - i) / FPS >= KO_MIN_S:
                # Hold while the ball stays parked (players jogging into position
                # aren't play), then until play has moved off the centre.
                e = j
                gone = 0
                while e < T:
                    gone = 0 if parked[e] else gone + 1
                    if gone > KO_GONE_S * FPS and (running[e] >= KO_RELEASE_RUNNERS
                                       or (not np.isnan(spots[e, 0]) and np.hypot(*spots[e]) >= KO_RELEASE_M)):
                        break
                    e += 1
                for f in range(i, e):
                    tyaw[f], tpitch[f], thfov[f] = centre
                    mode[f] = "kickoff"
                n_ko += 1
                i = e
            else:
                i = j
        print(f"kickoff: {n_ko} kick-off(s), {int(sum(m_ == 'kickoff' for m_ in mode))} frames held on the centre"
              f" (ball parked at the centre in {int(parked.sum())} frames)")
    if "goalkick" in features:
        run_1s = np.convolve(running, np.ones(int(FPS)) / int(FPS), mode="same")
        # Raw ball candidates (not the chain: it often fails to link them)
        # that place the ball far from each goal.
        raw_far = {side: ball_seen_far_from(rec, start, T, goal_at[side], GK_BALL_FAR_M, GK_RAW_CONF, GK_RAW_WINDOW_S)
                   for side in (-1, 1)}
        pen_depth = pose.k * P.PEN_DEPTH + GK_ZONE_EXTRA_M
        pen_z = pose.k * P.PEN_HALF + GK_ZONE_EXTRA_M
        flag = np.zeros(T, bool)
        frame_for = {}
        last_ko = -10 ** 9
        for i in range(T):
            if mode[i] == "kickoff":
                last_ko = i
            if len(pos[i]) < 4 or i - last_ko < KO_NO_GK_S * FPS:
                continue
            speed = np.hypot(*vel[i].T)
            for j, (x, z) in enumerate(pos[i]):
                side = 1 if x > 0 else -1
                gx, gz = goal_at[side]
                if side * (gx - x) > pen_depth or abs(z - gz) > pen_z or speed[j] > GK_STILL:
                    continue
                others = np.delete(pos[i], j, axis=0)
                d = np.hypot(*(others - pos[i][j]).T)
                # A known keeper in their area with the ball at hand is a goal kick whatever
                # the group is doing (a keeper alone is not: they are alone at every
                # kick-off); otherwise the lone-still-player pattern.
                is_keeper = any(np.hypot(*(kp - pos[i][j])) <= ROLE_MATCH_M for kp in keepers_at[i])
                keeper_kick = is_keeper and has_ball[i] and np.hypot(*(ball_at[i] - pos[i][j])) <= ROLE_KEEPER_BALL_M
                if has_ball[i] and np.hypot(*(ball_at[i] - goal_at[side])) > GK_BALL_FAR_M:
                    continue  # the ball is known and nowhere near this goal
                if not keeper_kick and raw_far[side][i]:
                    continue  # the detector just saw the ball far from this goal
                if (not keeper_kick and not np.isnan(spots[i, 0]) and run_1s[i] >= GK_HOT_FAR_RUNNERS
                        and np.hypot(*(spots[i] - goal_at[side])) > GK_HOT_FAR_M):
                    continue  # play is clearly elsewhere
                if not keeper_kick:
                    if d.min() < GK_ALONE_M or np.median(d) < GK_GROUP_M:
                        continue
                    if not near_goal_recently(i, side, GK_RECENT_S, GK_NEAR_GOAL_M):
                        continue
                fr = span(np.vstack([pos[i][j][None], others]), RESTART_MAX_HFOV)
                if fr is None:  # too wide: taker and the group's middle
                    aim, spread = target((pos[i][j] + np.median(others, axis=0)) / 2,
                                         np.vstack([pos[i][j][None], others]))
                    fr = finish(aim, spread, RESTART_MAX_HFOV)
                flag[i], frame_for[i] = True, (fr, side)
                break
        w = int(GK_WINDOW_S * FPS)
        frac = np.convolve(flag.astype(float), np.ones(2 * w + 1) / (2 * w + 1), mode="same")
        keep = frac >= GK_MIN_FRAC
        # A restart is a state: entered when the pattern shows, held (with the
        # latest framing) through the taker's run-up and kick, left when play
        # has clearly resumed or after GK_MAX_S, plus GK_FOLLOW_S.
        resumed = np.convolve((running >= GK_RESUME_RUNNERS).astype(float),
                              np.ones(int(GK_RESUME_S * FPS)) / int(GK_RESUME_S * FPS), mode="same") >= 0.99
        n_kicks, held, state, since, follow, last_fr = 0, 0, False, 0, 0, None
        gk2 = "gk2" in features
        side_now, last_seen, ended = 0, 0, {-1: -10 ** 9, 1: -10 ** 9}
        for i in range(T):
            if keep[i] and i in frame_for:
                fr, side = frame_for[i]
                if state and side == side_now:
                    last_fr, last_seen = fr, i
                elif not state and not (gk2 and i - ended[side] < GK_COOLDOWN_S * FPS):
                    last_fr, last_seen = fr, i
                    n_kicks += 1
                    state, since, side_now = True, i, side
            stop = state and ((resumed[i] and i - since > FPS) or i - since > GK_MAX_S * FPS
                              or (has_ball[i] and np.hypot(*(ball_at[i] - goal_at[side_now])) > GK_BALL_FAR_M))
            if state and gk2 and not stop:
                sp = spots[i]
                far = not np.isnan(sp[0]) and np.hypot(*(sp - goal_at[side_now])) > GK_LEAVE_M
                stop = (far and i - since > FPS) or i - last_seen > GK_GONE_S * FPS
            if stop:
                state, follow = False, int(GK_FOLLOW_S * FPS)
                ended[side_now] = i
            if state or follow > 0:
                tyaw[i], tpitch[i], thfov[i] = last_fr
                mode[i] = "goalkick"
                held += 1
                if not state:
                    follow -= 1
        print(f"goalkick: {n_kicks} restart(s), {held} frames framed on taker and group")

    net_side = np.zeros(T, int)  # netevent: goal side whose net moved recently (0: none)
    if "netevent" in features:
        paths = sorted((recpaths.cache(rec) / "detect").glob(f"net_*_{start:g}_*.json"))
        if paths:
            nd = json.loads(paths[0].read_text())
            arr, nfps = np.array(nd["net"]), nd["fps"]
            for col, side in ((0, -1), (1, 1)):
                s_ = arr[:, col]
                if s_.max() <= 0:
                    continue
                thr = max(NET_MIN, float(np.median(s_) + 4 * np.std(s_[s_ < np.percentile(s_, 90)])))
                hits = np.where(s_ > thr)[0]
                for h in hits:
                    a = int(h / nfps * FPS)
                    net_side[a:min(T, a + int(NET_HOLD_S * FPS))] = side
            print(f"netevent: {int((net_side != 0).sum())} frames after a net moved")
        else:
            print("netevent: no net_*.json for this clip (flowcands.py)")
    if "goalframe" in features or "netevent" in features:
        flag = np.zeros(T, bool)
        frame_for = {}
        for i in range(T):
            if len(pos[i]) < 4 or np.isnan(spots[i, 0]):
                continue
            if has_ball[i] and net_side[i] == 0:
                continue
            for side in (-1, 1):
                mouth = goal_at[side]
                if net_side[i] == side:
                    pass  # the net moved: show this goal whatever the hotspot is doing
                elif "goalframe" not in features or side * (mouth[0] - spots[i, 0]) <= GOAL_ZONE_M + 5:
                    continue  # the hotspot is already at this end
                g = pos[i][side * (mouth[0] - pos[i][:, 0]) <= GOAL_ZONE_M]
                if len(g) < GOAL_MIN_PLAYERS and net_side[i] != side:
                    continue
                if not len(g):
                    g = mouth[None]
                cl = pos[i][np.hypot(*(pos[i] - spots[i]).T) < 2 * HOT_BANDWIDTH_M]
                pts = np.vstack([cl, g, mouth[None]])
                fr = span(pts, GOAL_MAX_HFOV)
                if fr is None and near_goal_recently(i, side, GOAL_RECENT_S, GOAL_ZONE_M + 5):
                    fr = span(np.vstack([g, mouth[None]]), GOAL_MAX_HFOV)
                if fr is not None:
                    flag[i], frame_for[i] = True, fr
                    break
        keep = median_filter(flag.astype(np.uint8), int(FPS) | 1) > 0
        n = 0
        for i in range(T):
            if keep[i] and i in frame_for:
                tyaw[i], tpitch[i], thfov[i] = frame_for[i]
                mode[i] = "goalframe"
                n += 1
        print(f"goalframe: {n} frames widened to include a goal")

    if "ahead" in features or "aheadhot" in features:
        # Offline, so the next tracked ball is known. A frame without the
        # ball whose aim comes from a weak rule, with the ball tracked again
        # within AHEAD_S, drops that aim: it goes straight from the last
        # frame kept (the ball's last aim when the whole gap is this short,
        # else the weak rule's own) to the aim at the frame that ends the run.
        weak = AHEAD_WEAK + (AHEAD_WEAK_HOT if "aheadhot" in features else ())
        n_a = int(AHEAD_S * FPS)
        nxt, k = np.full(T, -1), -1
        for i in range(T - 1, -1, -1):
            if has_ball[i]:
                k = i
            nxt[i] = k
        skip = [mode[i] in weak and not has_ball[i] and 0 <= nxt[i] - i <= n_a for i in range(T)]
        n_skip, i = 0, 0
        while i < T:
            if not skip[i]:
                i += 1
                continue
            j = i
            while skip[j]:  # ends by the next ball frame at the latest
                j += 1
            a = i - 1 if i else j
            for f in range(i, j):
                w = (f - a) / (j - a) if j > a else 1.0
                for arr in (tyaw, tpitch, thfov):
                    arr[f] = (1 - w) * arr[a] + w * arr[j]
                mode[f] = "ahead"
            n_skip += j - i
            i = j
        print(f"ahead: {n_skip} frames of {', '.join(weak)} dropped (the ball tracked again within {AHEAD_S:g} s)")

    print(f"play: {len(tracks)} player tracks; running per frame median {int(np.median(running))}")
    for e in events:
        print(f"  lull {e['startS']:.1f}-{e['endS']:.1f} s"
              + (f": {e['restart']} in {e['restartFrames']} frames" if e["restart"] else ": held"))
    (recpaths.out(rec) / "follow" / "lulls.json").write_text(json.dumps(
        {"events": events, "running": running.tolist(), "startS": start, "fps": FPS}))
    # A readable log of which rule drove the camera: one line per change.
    def clock(t):
        return f"{int(t // 60):3d}:{t % 60:04.1f}"
    lines = [f"# camera log: {clock(start)} - {clock(start + T / FPS)}; columns: time, rule, aim yaw deg, width deg, ball tracked, hotspot xz"]
    for i in range(T):
        if i == 0 or mode[i] != mode[i - 1]:
            j = i
            while j < T and mode[j] == mode[i]:
                j += 1
            hot = "-" if np.isnan(spots[i, 0]) else f"({spots[i, 0]:.0f}, {spots[i, 1]:.0f})"
            lines.append(f"{clock(start + i / FPS)}  {mode[i]:9s}  {(j - i) / FPS:5.1f} s  aim {np.degrees(tyaw[i]):6.1f}"
                         f"  width {np.degrees(thfov[i]):3.0f}  ball {'yes' if has_ball[i] else 'no ':3s}  hot {hot}")
    (recpaths.out(rec) / "follow" / "camlog.txt").write_text("\n".join(lines) + "\n")
    # Per-frame players and aim, for diagnosing what the camera followed.
    (recpaths.out(rec) / "follow" / "play_debug.json").write_text(json.dumps({"startS": start, "fps": FPS, "frames": [
        {"pos": np.round(pos[i], 1).tolist(), "vel": np.round(vel[i], 1).tolist(),
         "ball": None if not has_ball[i] else np.round(ball_at[i], 1).tolist(),
         "hot": None if np.isnan(spots[i, 0]) else np.round(spots[i], 1).tolist(),
         "mode": mode[i], "running": int(running[i]),
         "aimYawDeg": round(float(np.degrees(tyaw[i])), 2), "hfovDeg": round(float(np.degrees(thfov[i])), 1)}
        for i in range(T)]}))
    return tyaw, tpitch, thfov


# ------------------------------------------------------------------- main

def apply_overrides(features: tuple) -> tuple:
    """"NAME=value" features set module constants for this run (value
    "a:b" makes a pair); the rest are returned as the feature flags."""
    flags = []
    for f in features:
        if "=" not in f:
            flags.append(f)
            continue
        name, val = f.split("=", 1)
        parts = [float(v) for v in val.split(":")]
        value = parts[0] if len(parts) == 1 else tuple(parts)
        if "." in name:  # another spike module's constant, e.g. ball.MAX_MISSED_S
            import importlib
            mod, attr = name.split(".", 1)
            setattr(importlib.import_module(mod), attr, value)
        else:
            assert name in globals(), f"unknown constant {name}"
            globals()[name] = value
        print(f"override {name} = {value}")
    return tuple(flags)


def passa_cache(out: Path, seg: int, start: float, seconds: float) -> Path:
    return out / f"passA_{seg}_{start:g}_{seconds:g}.json"


ALONE_MAX_SHIFT_DEG = 15.0  # Main alone: the view is turned at most this far to bring its side edge inside Main's frame
ALONE_EDGE_PX = 8           # ... this many pixels inside it (at REF_W)


def inside_main(cam: Camera, yaw: float, pitch: float, hfov: float, side: float, bottom: bool = False) -> bool:
    """Whether the view's edge on `side` (-1 left, +1 right), top to bottom, lies within Main's
    frame from left to right; or, with `bottom`, whether the view's bottom edge lies above the
    frame's. A view pitched down reaches farther sideways at its bottom corners than at its
    middle, and Main's frame isn't level in the panorama, so the edges' angles alone don't say."""
    th = np.tan(hfov / 2)
    z = direction(yaw, pitch)
    x = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    y = np.cross(z, x)
    if bottom:
        u = np.linspace(-1, 1, 9) * th
        _, py, _ = cam.project(u[:, None] * x + th * OUT_H / OUT_W * y + z)
        return bool(((py >= 0) & (py <= cam.h - 1 - ALONE_EDGE_PX)).all())
    v = np.linspace(-1, 1, 7) * th * OUT_H / OUT_W
    px, _, _ = cam.project(side * th * x + v[:, None] * y + z)
    return bool(((px >= ALONE_EDGE_PX) & (px <= cam.w - 1 - ALONE_EDGE_PX)).all())


def plan_path(rec: Path, out: Path, seg: int, start: float, dets, extent, aim: str, features: tuple,
              alone=None, main_yaw=None, main_cam: Camera | None = None):
    """From pass A's detections to the camera path (yaw, pitch, hfov per
    frame, radians): the per-frame aim, then smoothing and the pan-speed
    cap. Writes path_<tag>.json. `alone`: per frame, True where Secondary
    has no footage; the view then stays inside what Main sees
    (`main_yaw`: its left and right edge, radians; `main_cam`: Main's
    camera, for the view's corners)."""
    y0, y1, p0, p1 = extent
    T = len(dets)
    if aim == "play":
        tyaw, tpitch, thfov = play_targets(rec, dets, extent, start, features)
    else:
        tyaw, tpitch, thfov = np.zeros(T), np.zeros(T), np.zeros(T)
        last = (0.5 * (y0 + y1), 0.5 * (p0 + p1), np.radians(MAX_HFOV))
        for i, fd in enumerate(dets):
            if len(fd) >= 2:
                yw = np.array([d[0] for d in fd])
                pt = np.array([d[1] for d in fd])
                lo_, hi_ = np.percentile(yw, [15, 85])
                spread = hi_ - lo_ + 2 * np.radians(MARGIN_DEG)
                last = (np.median(yw), np.median(pt),
                        np.clip(spread, np.radians(MIN_HFOV), np.radians(MAX_HFOV)))
            tyaw[i], tpitch[i], thfov[i] = last
    win = int(FPS) | 1
    sig = SMOOTH_S * FPS
    yaw = gaussian_filter1d(median_filter(tyaw, win, mode="nearest"), sig, mode="nearest")
    pitch = gaussian_filter1d(median_filter(tpitch, win, mode="nearest"), 2 * sig, mode="nearest")
    hfov = gaussian_filter1d(median_filter(thfov, 3 * win, mode="nearest"), 2 * sig, mode="nearest")
    vmax = np.radians(MAX_PAN_DEG_S) / FPS
    for i in range(1, T):
        yaw[i] = yaw[i - 1] + np.clip(yaw[i] - yaw[i - 1], -vmax, vmax)
    # Never show past the canvas's left or right edge: the pan stops at the
    # edge and the view narrows so the edge stays put (the aim point stays
    # in view), down to EDGE_MIN_HFOV.
    both_lo, both_hi = y0 + np.radians(EDGE_MARGIN_DEG), y1 - np.radians(EDGE_MARGIN_DEG)
    floor = np.radians(EDGE_MIN_HFOV)
    n_edge = 0
    n_alone = int(np.sum(alone[:T])) if alone is not None and main_yaw is not None else 0
    for i in range(T):
        lo, hi = both_lo, both_hi
        if n_alone and i < len(alone) and alone[i]:  # Main alone: its own edges are the canvas's
            lo, hi = max(lo, main_yaw[0] + np.radians(EDGE_MARGIN_DEG)), min(hi, main_yaw[1] - np.radians(EDGE_MARGIN_DEG))
            yaw[i] = np.clip(yaw[i], lo + floor / 2, hi - floor / 2)
        half = hfov[i] / 2
        if yaw[i] - half < lo:
            w = max(floor, min(hfov[i], 2 * (yaw[i] - lo)))
            hfov[i], yaw[i] = w, lo + w / 2
            n_edge += 1
        elif yaw[i] + half > hi:
            w = max(floor, min(hfov[i], 2 * (hi - yaw[i])))
            hfov[i], yaw[i] = w, hi - w / 2
            n_edge += 1
    if n_edge:
        print(f"edges: view held at the canvas edge in {n_edge} frames ({100 * n_edge / T:.0f}%)")
    if n_alone:
        print(f"Main alone in {n_alone} frames ({100 * n_alone / T:.0f}%): Secondary has no footage there")
    # Keep the view inside what the phones saw vertically.
    vfov = 2 * np.arctan(np.tan(hfov / 2) * OUT_H / OUT_W)
    pitch = np.clip(pitch, p0 + vfov / 2, p1 - vfov / 2)
    if n_alone and main_cam is not None:
        # Main alone, and the view's corners: turn it towards Main until the
        # edge on Secondary's side is inside Main's frame, top to bottom, and
        # lift it until its bottom edge is (the canvas reaches lower where
        # Secondary looked).
        side = -1.0 if main_yaw[0] - y0 > y1 - main_yaw[1] else 1.0  # the side Secondary is on
        cam, top = main_cam.at(REF_W), np.radians(ALONE_MAX_SHIFT_DEG)

        def least(fits) -> float:
            """The least shift (radians, up to `top`) at which fits(shift) holds."""
            if fits(0.0):
                return 0.0
            a, b = 0.0, top
            for _ in range(10):
                mid = (a + b) / 2
                a, b = (a, mid) if fits(mid) else (mid, b)
            return b
        for i in np.flatnonzero(alone[:T]):
            for _ in range(2):  # each moves the other's edge a little
                yaw[i] -= side * least(lambda s: inside_main(cam, yaw[i] - side * s, pitch[i], hfov[i], side))
                pitch[i] -= least(lambda s: inside_main(cam, yaw[i], pitch[i] - s, hfov[i], side, bottom=True))
    tag = "_".join([aim, *features])
    (out / f"path_{tag}.json").write_text(json.dumps({
        "segment": seg, "startS": start, "fps": FPS, "aim": aim,
        "yawDeg": np.round(np.degrees(yaw), 2).tolist(),
        "pitchDeg": np.round(np.degrees(pitch), 2).tolist(),
        "hfovDeg": np.round(np.degrees(hfov), 2).tolist()}))
    print(f"path: yaw {np.degrees(yaw.min()):.0f}..{np.degrees(yaw.max()):.0f} deg,"
          f" hfov {np.degrees(hfov.min()):.0f}..{np.degrees(hfov.max()):.0f} deg")
    return yaw, pitch, hfov



def main(rec: Path, seg: int, start: float, seconds: float, aim: str = "play", features: tuple = ()) -> None:
    sw = Stopwatch()
    # OSB_FOLLOW_PROFILE=1 times the parts of each stage; =path also
    # profiles path planning by function (which slows it by a fifth).
    profile = os.environ.get("OSB_FOLLOW_PROFILE") in ("1", "path")
    by_function = os.environ.get("OSB_FOLLOW_PROFILE") == "path"

    def part(name: str) -> None:
        """OSB_FOLLOW_PROFILE=1: a lap for one part of a stage, taken once
        the GPU has finished what was queued (work there is otherwise
        charged to whichever later step waits for a result). The waiting
        slows the pass a little, so it is off unless asked for."""
        if profile:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sw.lap(name)
    manifest = json.loads((rec / "manifest.json").read_text())
    report = json.loads((rec / "phase0" / "report.json").read_text())
    devs = phase0.paired_devices(manifest, report)
    out = recpaths.out(rec) / "follow"  # paths, logs, debug images and the render
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = recpaths.cache(rec) / "follow"  # the pass A cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = passa_cache(cache_dir, seg, start, seconds)
    if os.environ.get("OSB_NO_RENDER") and cache.exists():
        c = json.loads(cache.read_text())
        print(f"pass A from {cache.name}")
        flip = [report["upsideDown"]["main"], report["upsideDown"]["secondary"]]
        plan_path(rec, out, seg, start, [[tuple(d) for d in fd] for fd in c["dets"]], tuple(c["extent"]),
                  aim, features, np.array(c["alone"], bool) if c.get("alone") else None, c.get("mainYaw"),
                  setup_cameras(rec, report, devs, flip)[0])
        return
    flip = [report["upsideDown"]["main"], report["upsideDown"]["secondary"]]
    def streams_at(t0, secs, width):
        return [prefetch(game_stream(rec, devs, report, ph, seg, t0, secs, width)) for ph in (0, 1)]

    cm, cs = setup_cameras(rec, report, devs, flip)
    sw.lap("setup cameras")

    # Pass A panorama: equirectangular over everything either phone sees.
    lo = [cm.at(CAL_W), cs.at(CAL_W)]
    edge = []
    for c in lo:
        xs = np.linspace(0, c.w - 1, 40)
        ys = np.linspace(0, c.h - 1, 24)
        px = np.r_[np.c_[xs, 0 * xs], np.c_[xs, 0 * xs + c.h - 1], np.c_[0 * ys, ys], np.c_[0 * ys + c.w - 1, ys]]
        edge.append(c.unproject(px))
    rays = np.concatenate(edge)
    yaws = np.arctan2(rays[:, 0], rays[:, 2])
    pitches = np.arctan2(rays[:, 1], np.hypot(rays[:, 0], rays[:, 2]))
    step = np.radians(PANO_DEG_PER_PX)
    y0, y1, p0, p1 = yaws.min(), yaws.max(), pitches.min(), pitches.max()
    PW, PH = int((y1 - y0) / step), int((p1 - p0) / step)
    YY, PP = np.meshgrid(y0 + np.arange(PW) * step, p0 + np.arange(PH) * step)
    pano_dirs = direction(YY, PP)
    pmaps, pweights = [], []
    for c in lo:
        x, y, ok = c.project(pano_dirs)
        pmaps.append((x, y))
        pweights.append(c.edge_weight(x, y, ok))
    print(f"pass A panorama {PW}x{PH}, yaw {np.degrees(y0):.0f}..{np.degrees(y1):.0f} deg")
    # Columns where both phones see something; the seam runs through them.
    both = (pweights[0] > 0) & (pweights[1] > 0)
    ocols = np.flatnonzero(both.any(0))
    c0, c1 = int(ocols.min()), int(ocols.max()) + 1
    main_right = YY[0][pweights[0].any(0)].mean() > YY[0][pweights[1].any(0)].mean()
    print(f"overlap yaw {np.degrees(y0 + c0 * step):.1f}..{np.degrees(y0 + c1 * step):.1f} deg,"
          f" Main on the {'right' if main_right else 'left'}")
    # Where Secondary has no footage the game is Main alone: the seam goes
    # to Secondary's far side (Main fills the overlap), blobs count only
    # where Main sees, and the view stays between Main's own edges (the
    # middle half of its left and right frame edges; the corners reach
    # farther, but not at the height the pitch is).
    main_sees = pweights[0] > 0
    c_main = lo[0]
    mid = np.linspace(c_main.h / 4, 3 * c_main.h / 4, 12)
    side = [c_main.unproject(np.c_[0 * mid + x, mid]) for x in (0, c_main.w - 1)]
    side_yaw = [np.arctan2(r[:, 0], r[:, 2]) for r in side]
    lo_side, hi_side = sorted(side_yaw, key=np.median)
    main_yaw = [float(lo_side.max()), float(hi_side.min())]
    seam_alone = (y0 - 1.0) if main_right else (y1 + 1.0)

    # Exposure: match Secondary to Main in the overlap, on a frame of the
    # clip itself (so a clip needs only the video it covers; this used to
    # read the middle of the segment the cameras were calibrated on).
    gains = [np.float32(1.0), np.float32(1.0)]
    at = exposure_moment(devs, report, seg, start, seconds)
    if at is None:
        print("secondary gain 1.000 (Secondary has no footage in the clip)")
    else:
        (key_a, t_a), (key_b, t_b) = at
        a = phase0.frames_at(rec / key_a, t_a, 1, FPS, CAL_W, flip[0])[0]
        b = phase0.frames_at(rec / key_b, t_b, 1, FPS, CAL_W, flip[1])[0]
        wa, wb = pweights
        ov = (wa > 0) & (wb > 0)
        ia = cv2.remap(a, *pmaps[0], cv2.INTER_LINEAR)[ov].astype(np.float32)
        ib = cv2.remap(b, *pmaps[1], cv2.INTER_LINEAR)[ov].astype(np.float32)
        gain_s = (ia.mean(0) + 1) / (ib.mean(0) + 1)
        gains[1] = np.float32(gain_s.mean())
        print(f"secondary gain {gains[1]:.3f}")

    dev = gpu.device()
    lo_h = round(CAL_W * 9 / 16)
    warper = gpu.PanoWarper(pmaps, pweights, flip, CAL_W, lo_h, gains, c0, c1, dev)
    print(f"GPU: {dev}")
    sw.lap("setup refine+maps")
    # Pass A: detect moving blobs on the turf.
    warm = min(WARMUP_S, start)
    a_start = start - warm
    # On an NVIDIA GPU the whole frame stays on it: the background model
    # (gpu.MOG2, OpenCV's), the masks' clean-up and the seam's cost, with the
    # seam searched in a process of its own. The CPU's share of a frame was
    # 54 ms there against the GPU's 9, on four CPUs shared with the ball
    # pass. Elsewhere (a Mac's GPU shares the CPU's memory and its CPUs are
    # many and fast) the panorama comes back for OpenCV, as it always did.
    # OSB_PASS_A=gpu|cpu picks one, to compare them.
    on_gpu = os.environ.get("OSB_PASS_A", "gpu" if dev.type == "cuda" else "cpu") == "gpu"
    print(f"pass A background and seam cost on the {'GPU' if on_gpu else 'CPU'}")
    streams = streams_at(a_start, warm + seconds, CAL_W)
    missing = phase0.secondary_missing(manifest, report, phase0.game_start(manifest, seg) + a_start,
                                       int(round((warm + seconds) * FPS)) + 1, FPS)
    relearn_until = 0
    dets: list[list[tuple[float, float, float]]] = []
    field = None
    n_warm = int(warm * FPS)
    kernel = np.ones((3, 3), np.uint8)
    sample = None
    alones: list[bool] = []
    # On an NVIDIA GPU the seam is searched there too (seam.GpuSeams).
    # OSB_SEAM=worker keeps the search in Python, in a process of its own;
    # =check does both and counts the frames whose seams differ.
    seam_how = os.environ.get("OSB_SEAM", "kernel") if on_gpu and dev.type == "cuda" else "worker"
    seam_on_gpu = seam_how in ("kernel", "check")
    if seam_on_gpu:
        try:
            seamer = GpuSeams(2 * SEAM_LAMBDA, check=seam_how == "check")
        except Exception as e:
            print(f"seam: the GPU search is not available ({type(e).__name__}: {e}); searching in Python", flush=True)
            seam_on_gpu = False
    if not seam_on_gpu:
        seamer = Seams(2 * SEAM_LAMBDA, worker=on_gpu)
    # Labelling a frame's blobs is OpenCV on the CPU, 6 ms a frame: on two
    # threads of its own (OpenCV lets other Python run meanwhile), so the
    # GPU's next frame doesn't wait for it. At most 64 frames' masks wait.
    labellers = ThreadPoolExecutor(2)
    waiting = threading.Semaphore(64)

    def label(fg):
        try:
            n, lab, stats, cent = cv2.connectedComponentsWithStats(fg)
            found = []
            for k in range(1, n):
                x, y, w, h, area = stats[k]
                feet_x, feet_y = x + w // 2, min(y + h, PH - 1)
                if area < 12 or h < 5 or w > 3 * h or not field[feet_y, feet_x]:
                    continue
                found.append((float(YY[0, int(cent[k][0])]), float(PP[int(cent[k][1]), 0]), float(area),
                              float(PP[feet_y, 0])))
            return found
        finally:
            waiting.release()
    if on_gpu:
        mog = gpu.MOG2(PH, PW, dev, history=300, var_threshold=24)
        main_hidden = torch.tensor(~main_sees, device=dev)
        no_overlap = torch.tensor(~both[:, c0:c1], device=dev)
    else:
        mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=24, detectShadows=True)
    nA = 0
    for i, (fa, fb) in enumerate(zip(*streams)):
        nA += 1
        sw.lap("A: decode")
        alone = bool(missing[min(i, len(missing) - 1)])
        alones.append(alone)
        frames = [gpu.upload_nv12(f, CAL_W, lo_h, dev) for f in (fa, fb)]
        part("A: frames to planes")
        # After the warm-up, learn the background slowly (~a minute), so a
        # player standing still (a keeper waiting to take a goal kick) stays
        # foreground instead of fading in after ~10 s. When Secondary's
        # footage ends or begins half the panorama changes at once: learn
        # that quickly, or it is all foreground for the minute.
        if i and alone != bool(missing[min(i - 1, len(missing) - 1)]):
            relearn_until = i + int(RELEARN_S * FPS)
        rate = -1 if i < n_warm else RELEARN_RATE if i < relearn_until else 1 / (60 * FPS)
        # Seam: avoid players and places where the two phones disagree.
        # Searched on row pairs; it moves slowly, so half the rows is plenty.
        if on_gpu:
            pano, cost = warper.warp_gpu(frames, main_only=alone)
            part("A: warp")
            fg = mog.apply(pano, rate)
            part("A: background model")
            if alone:
                fg[main_hidden] = 0
            fg = (fg == 255).float()
            cost = cost + PLAYER_COST * gpu.dilate(fg[:, c0:c1], 7)
            cost[no_overlap] = 50.0
            half = cost[: PH // 2 * 2].reshape(PH // 2, 2, -1).mean(1)
            # The blobs' mask, opened and grown as below, ready for OpenCV to label.
            fg = gpu.dilate(gpu.dilate(gpu.erode(fg, 3), 3), 3, iterations=2).to(torch.uint8)
            part("A: seam cost and mask")
            if not seam_on_gpu:
                half = half.cpu().numpy()
            fg = fg.cpu().numpy()
            sw.lap("A: to the CPU" if profile else "A: warp+background")
        else:
            pano, cost = warper.warp(frames, main_only=alone)
            sw.lap("A: warp+blend")
            fg = mog.apply(pano, learningRate=rate)
            if alone:
                fg[~main_sees] = 0
            sw.lap("A: background")
            players = cv2.dilate((fg[:, c0:c1] == 255).astype(np.uint8), np.ones((7, 7), np.uint8))
            cost += PLAYER_COST * players
            cost[~both[:, c0:c1]] = 50.0
            half = cost[: PH // 2 * 2].reshape(PH // 2, 2, -1).mean(1)
        seamer.submit(half, alone)
        sw.lap("A: seam")
        if i == n_warm:
            bg = mog.background_image() if on_gpu else mog.getBackgroundImage()
            cv2.imwrite(str(out / "background.jpg"), bg)
            # Blobs count where the pitch is: from the fitted pitch, or
            # (OSB_FIELD=colour, or no fitted pitch) the largest green area
            # of the background, as it was before.
            field = None if os.environ.get("OSB_FIELD") == "colour" else pitch_field(rec, YY, PP)
            how = "the fitted pitch"
            if field is None:
                hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
                turf = ((hsv[..., 0] > 30) & (hsv[..., 0] < 95) & (hsv[..., 1] > 40)).astype(np.uint8) * 255
                turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
                n, lab, stats, _ = cv2.connectedComponentsWithStats(turf)
                field = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
                how = "the background's largest green area"
            print(f"pass A: blobs kept on {how}, {100 * field.mean():.0f}% of the panorama", flush=True)
        if i < n_warm:
            continue
        if not on_gpu:
            fg = cv2.morphologyEx((fg == 255).astype(np.uint8), cv2.MORPH_OPEN, kernel)
            fg = cv2.dilate(fg, kernel, iterations=2)
        waiting.acquire()
        dets.append(labellers.submit(label, fg))
        sw.lap("A: blobs")
        if len(dets) == int(seconds * FPS / 2):
            sample = (pano.cpu().numpy() if on_gpu else pano.copy(), len(dets) - 1, i)
    dets = [d.result() for d in dets]
    labellers.shutdown()
    sw.lap("A: blobs")
    if on_gpu and mog.check_report():
        print(mog.check_report(), flush=True)
    # Every frame's seam, on all the panorama's rows; the warm-up's are dropped.
    seam_cols = [np.r_[np.repeat(h, 2), h[-1:]][:PH] for h in seamer.results()]
    seams = [np.full(PH, seam_alone) if alone else y0 + (c0 + seam) * step
             for seam, alone in list(zip(seam_cols, alones))[n_warm:n_warm + len(dets)]]
    sw.lap("A: seam")
    if sample is not None:
        pano, at, i = sample
        for yw, pt, *_ in dets[at]:
            cv2.circle(pano, (int((yw - y0) / step), int((pt - p0) / step)), 6, (0, 0, 255), 2)
        cv2.polylines(pano, [np.c_[c0 + seam_cols[i], np.arange(PH)].astype(np.int32)], False, (255, 255, 0), 1)
        cv2.imwrite(str(out / "detections.jpg"), pano)
    sy = np.degrees(np.array(seams))
    print(f"seam yaw at the horizon row: {np.percentile(sy[:, PH // 2], [5, 50, 95]).round(1)} deg")
    counts = [len(d) for d in dets]
    alone_frames = missing[n_warm:n_warm + len(dets)]
    print(f"pass A: {len(dets)} frames, players detected per frame median {int(np.median(counts))}"
          f" (range {min(counts)}-{max(counts)})")

    if os.environ.get("OSB_NO_RENDER") or profile:  # pass A's result, to plan the path again without the video
        passa_cache(cache_dir, seg, start, seconds).write_text(json.dumps({
            "dets": dets, "extent": [y0, y1, p0, p1], "alone": alone_frames.tolist(), "mainYaw": main_yaw}))
    if by_function:
        import cProfile
        import pstats

        prof = cProfile.Profile()
        prof.enable()
    pano_only = aim == "pano"  # no path, so no ball, roles or pitch files are read
    if not pano_only:
        yaw, pitch, hfov = plan_path(rec, out, seg, start, dets, (y0, y1, p0, p1), aim, features, alone_frames,
                                     main_yaw, cm)
    if by_function:
        prof.disable()
        print("path planning, by function:", flush=True)
        pstats.Stats(prof, stream=sys.stdout).strip_dirs().sort_stats("cumulative").print_stats(40)
    sw.lap("path")
    if os.environ.get("OSB_NO_RENDER"):
        print("OSB_NO_RENDER set: stopping before pass B")
        return
    T = len(dets)
    tag = "_".join([aim, *features])

    # Pass B: render the virtual camera from full-resolution frames. Each
    # pixel comes from one phone, switching at that frame's seam. With
    # OSB_PANO=<file.mp4> the full-field panorama is rendered from the same
    # frames and seams into that file (and <file>.json says what it covers);
    # aim "pano" renders the panorama alone, to follow/follow_pano.mp4
    # unless OSB_PANO names another file.
    feather, tone = np.radians(SEAM_FEATHER_DEG), np.radians(TONE_FEATHER_DEG)
    seams_t = torch.tensor(np.array(seams), dtype=torch.float32, device=dev)
    renderer = enc = pano = pano_enc = None
    if not pano_only:
        out_h = int(os.environ.get("OSB_RENDER_HEIGHT") or OUT_H)
        if out_h not in PIECE_RATE:
            sys.exit(f"OSB_RENDER_HEIGHT={out_h}: the render is one of {sorted(PIECE_RATE)} high")
        out_w = out_h * OUT_W // OUT_H
        print(f"pass B: rendering {out_w} x {out_h}", flush=True)
        renderer = gpu.ViewRenderer([cm, cs], flip, SRC_W, out_w, out_h, gains, main_right,
                                    p0, step, feather, tone, dev)
        enc = NV12Encoder(out / f"follow_{tag}.mp4", out_w, out_h, FPS, *PIECE_RATE[out_h])
    pano_path = os.environ.get("OSB_PANO") or (str(out / "follow_pano.mp4") if pano_only else None)
    if pano_path:
        pano = gpu.PanoRenderer([cm, cs], flip, SRC_W, (y0, y1, p0, p1), PANO_PX_PER_DEG, gains, main_right,
                                p0, step, feather, tone, dev)
        print(f"pass B: panorama {pano.ow} x {pano.oh} at {PANO_PX_PER_DEG:.2f} px/deg, yaw {np.degrees(y0):.1f}.."
              f"{np.degrees(y1):.1f}, pitch {np.degrees(p0):.1f}..{np.degrees(p1):.1f} deg", flush=True)
        pano_enc = NV12Encoder(Path(pano_path), pano.ow, pano.oh, FPS, PANO_BITRATE, None)
    streams = streams_at(start, seconds, SRC_W)
    for i, (fa, fb) in enumerate(zip(*streams)):
        sw.lap("B: decode")
        if i >= T:
            break
        frames = [gpu.upload_nv12(f, SRC_W, SRC_H, dev) for f in (fa, fb)]
        part("B: frames to planes")
        if renderer is not None:
            # The frame stays on the GPU: the encoder's thread copies it down and writes it.
            frame = renderer.render(frames, yaw[i], pitch[i], hfov[i], seams_t[i], on_gpu=True)
            part("B: render")
            sw.lap("B: render")
            enc.write(frame)
            sw.lap("B: encode (waiting for room)")
        if pano is not None:
            frame = pano.render_frame(frames, seams_t[i], on_gpu=True)
            sw.lap("B: panorama render")
            pano_enc.write(frame)
            sw.lap("B: panorama encode (waiting for room)")
        if i % 300 == 0:
            print(f"pass B: frame {i}/{T}", flush=True)
    for e in (enc, pano_enc):
        if e is not None:
            e.close()
    sw.lap("B: encode (the last frames)")
    if enc is not None:
        print(f"pass B: the encoder's thread was busy {enc.busy_s:.1f} s copying frames down and writing them",
              flush=True)
        print(f"wrote {out / f'follow_{tag}.mp4'}")
    if pano is not None:
        Path(pano_path).with_suffix(".json").write_text(json.dumps(
            {"segment": seg, "startS": start, "seconds": seconds, **pano.meta}, indent=1) + "\n")
        print(f"wrote {pano_path}")
    print("time by stage:\n" + sw.report({"A": nA, "B": T}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
         sys.argv[5] if len(sys.argv) > 5 else "play",
         apply_overrides(tuple(f for f in sys.argv[6].split(",") if f)) if len(sys.argv) > 6 else ())
