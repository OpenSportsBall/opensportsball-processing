#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "scipy>=1.13", "opencv-python-headless>=4.10", "torch>=2.4"]
# ///
"""Are the pitch's four corners and one point on the halfway line enough?

    uv run processing/spikes/pitchfive.py <recording> [--seeds 3] [--noise-px 3] [--bench <pitch fixture>] [--json out.json]

The pitch check could ask for five points (the four corners, and a point
on the halfway line close to the camera) instead of the 13 keypoints
pitchtap asks for. This fits a recording's pitch from each set of points,
from no earlier fit, and says how far each fit is from what is known:

  13 taps     the tapped keypoints (pitch/taps.json, post bases left out)
  4 corners   the corner flags and the far corners
  5 points    those, and the halfway line where it is 7 deg above the
              panorama's bottom edge

Each set is fitted two ways. "first fit+": as the pitch check does it,
the lines with the points (pitch.py's taps mode) starting from the fit the
engine made before anyone tapped (pitch_lines_only.json or
pitch_before_taps.json; made here from the paint when the recording has
neither). "cold": from no earlier fit: (1) the points alone, from several
camera heights; (2) corners don't say how big the pitch is, so its size
is searched for where the inside markings lie best on the paint; (3) the
lines with the points. The result after (1)+(2) is scored too ("cold,
points only"): what the points give without help from the paint.

Where the points come from: the near corners are the recording's taps;
the far corners and the halfway point are where its own pitch.json (the
reference) puts them, since nobody has tapped those. That flatters the
corner sets: those three points agree with a pitch model exactly, as a
tap on a real panorama doesn't. A point outside the panorama is left out.
With --seeds N every set is fitted N more times with its points moved by
--noise-px (s.d., each axis): how much a finger's error costs. With
--bench the unmoved fits are also scored against that fixture's traced
markings (pitchbench.py; the fixture must be of this recording's
panorama, as night-2026-10-21 is of rec4cal's).

Scores: the tapped keypoints' distance from where the fit puts them
(panorama px, 0.03 deg); and how far apart the fit and the reference put
the same directions on the ground, over a grid of the pitch (metres).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pitch as P  # noqa: E402
import pitchbench  # noqa: E402

CORNERS = {"left corner flag": (-1, -1), "right corner flag": (1, -1),
           "far left corner flag": (-1, 1), "far right corner flag": (1, 1)}
HALFWAY = "halfway near side"
HALFWAY_ABOVE_BOTTOM_DEG = 7.0
START_HEIGHTS = (2.0, 3.0, 4.5, 6.0, 8.0)
SCALES = np.geomspace(0.5, 1.6, 71)
INSIDE = tuple(range(5, 20))  # pitch._elements: the centre circle and both ends' boxes and arcs


def targets(pose: P.PitchPose) -> dict:
    tg = P.tap_targets(pose)
    for n, (sx, sz) in CORNERS.items():
        tg[n] = (sx * pose.L / 2, sz * pose.W / 2)
    return tg


def ray(yaw, pitch) -> np.ndarray:
    y, p = np.radians(yaw), np.radians(pitch)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])


def halfway_px(pose: P.PitchPose, yaw: float, pitch: float) -> float:
    """A direction's angle from the fit's halfway line, in panorama px."""
    d = pose.directions(np.array([[0.0, -pose.W / 2], [0.0, pose.W / 2]]))
    n = np.cross(d[0], d[1])
    r = ray(yaw, float(pose.unwarp(yaw, pitch)))
    return float(np.degrees(np.arcsin(np.clip(n @ r / np.linalg.norm(n), -1, 1))) / P.DEG_PER_PX)


def point_resid(pose: P.PitchPose, pano: P.Pano, pts: dict) -> np.ndarray:
    names = [n for n in pts if n != HALFWAY]
    tg = targets(pose)
    a = pose.angles(np.array([tg[n] for n in names]))
    x, y = pano.to_px(a[:, 0], a[:, 1])
    ox, oy = pano.to_px(np.array([pts[n][0] for n in names]), np.array([pts[n][1] for n in names]))
    r = np.c_[x - ox, y - oy].ravel()
    if HALFWAY in pts:
        r = np.r_[r, halfway_px(pose, *pts[HALFWAY])]
    return r / P.TAP_PX


def fit(dist: np.ndarray, pano: P.Pano, pts: dict, start: P.PitchPose | None = None) -> tuple[P.PitchPose, P.PitchPose]:
    """The pitch from these points and the paint, from `start` or from no
    earlier fit: (before the lines: `start`, or the fit after the points
    and the size search; after the lines too)."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    if start is not None:
        return start, with_lines(dist, pano, pts, start.vector())
    sized = any(n not in CORNERS and n != HALFWAY and n != "halfway far end" for n in pts)  # a box or circle point
    free = [0, 1, 2, 3, 4, 5, 6, 7] if sized else [0, 1, 2, 3, 4, 5, 7]
    best = None
    for h in START_HEIGHTS:
        v = P.PitchPose(P.START_POSE).vector()
        v[2] = h

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            return point_resid(P.PitchPose(p), pano, pts)

        sol = least_squares(resid, v[free], x_scale=P.X_SCALE[free], diff_step=1e-3)
        v[free] = sol.x
        if v[2] > 0.5 and (best is None or sol.cost < best[0]):
            best = (sol.cost, v.copy())
    v = best[1]

    def line_cost(p, trunc=40.0, only=INSIDE):
        pose = P.PitchPose(p)
        a = pose.angles(P.pitch_lines(pose.L, pose.W, pose.k, only=only))
        x, y = pano.to_px(a[:, 0], a[:, 1])
        ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
        return float(np.minimum(map_coordinates(dist, [y[ok], x[ok]], order=1), trunc).mean()) if ok.sum() > 50 else trunc

    if not sized:
        # Camera and pitch grown together look the same at the corners; the boxes and circle don't grow.
        def scaled(s):
            p = v.copy()
            p[[0, 1, 2, 6, 7]] *= s
            return p
        v = scaled(min(SCALES, key=lambda s: line_cost(scaled(s))))
    return P.PitchPose(v.copy()), with_lines(dist, pano, pts, v)


def with_lines(dist: np.ndarray, pano: P.Pano, pts: dict, v: np.ndarray) -> P.PitchPose:
    """pitch.py's taps mode: the lines and the points together, from pose vector v."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    v = v.copy()
    free = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
    for trunc in (40, 12, 6):
        dt = cv2.GaussianBlur(np.minimum(dist, trunc), (0, 0), max(1.0, trunc / 6))

        def resid(sub, v=v):
            p = v.copy()
            p[free] = sub
            pose = P.PitchPose(p)
            a = pose.angles(P.pitch_lines(pose.L, pose.W, pose.k))
            x, y = pano.to_px(a[:, 0], a[:, 1])
            ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
            r = np.zeros(len(x))
            r[ok] = map_coordinates(dt, [y[ok], x[ok]], order=1)
            return np.concatenate([r / trunc, P.TAP_WEIGHT * point_resid(pose, pano, pts)])

        v[free] = least_squares(resid, v[free], loss="soft_l1", f_scale=0.3, x_scale=P.X_SCALE[free], diff_step=1e-3).x
    return P.PitchPose(v)


def ground(pose: P.PitchPose, ang: np.ndarray) -> np.ndarray:
    """Where panorama directions meet this fit's ground, in its pitch metres (nan: never)."""
    out = np.full((len(ang), 2), np.nan)
    for i, (yaw, pitch) in enumerate(ang):
        u, drop = pose.ground_track(float(yaw), float(pitch))
        if drop > 1e-6:
            out[i] = np.array([pose.cx, pose.cz]) + pose.h / drop * np.asarray(u)
    return out


def score(pose: P.PitchPose, ref: P.PitchPose, taps: dict, pano: P.Pano) -> dict:
    tg = targets(pose)
    err = []
    for n, (yaw, pitch) in taps.items():
        a = pose.angles(np.array([tg[n]]))[0]
        err.append(float(np.hypot(*(np.array(pano.to_px(a[0], a[1])) - np.array(pano.to_px(yaw, pitch))))))
    gx, gz = np.meshgrid(np.linspace(-0.5, 0.5, 13), np.linspace(-0.5, 0.5, 9))
    grid = np.c_[gx.ravel() * ref.L, gz.ravel() * ref.W]
    ang = ref.angles(grid)
    seen = (ang[:, 0] > P.YAW_RANGE[0]) & (ang[:, 0] < P.YAW_RANGE[1])
    d = np.linalg.norm(ground(pose, ang[seen]) - grid[seen], axis=1)
    d = np.where(np.isnan(d), 999.0, d)
    return {"tapMedianPx": float(np.median(err)), "tapWorstPx": float(np.max(err)),
            "groundMedianM": float(np.median(d)), "ground90M": float(np.percentile(d, 90)), "groundWorstM": float(d.max()),
            "lengthM": pose.L, "widthM": pose.W, "heightM": pose.h}


def load(rec: Path):
    """(background, paint colour, reference fit, tapped keypoints, the five points)."""
    d = rec / "pitch"
    bg = cv2.imread(str(d / "background.png"))
    ref = P.pose_from_json(json.loads((d / "pitch.json").read_text()))
    known = P.tap_targets(ref)
    taps = {n: (t["yaw"], t["pitch"]) for n, t in json.loads((d / "taps.json").read_text()).items()
            if not t.get("skipped") and n in known}
    five = {}
    for n, (sx, sz) in CORNERS.items():
        five[n] = taps[n] if n in taps else tuple(ref.angles(np.array([[sx * ref.L / 2, sz * ref.W / 2]]))[0])
    a = ref.angles(np.c_[np.zeros(40000), np.linspace(-ref.W / 2, ref.W / 2, 40000)])
    five[HALFWAY] = tuple(a[np.argmin(np.abs(a[:, 1] - (P.PITCH_RANGE[1] - HALFWAY_ABOVE_BOTTOM_DEG)))])
    for n, (yaw, pitch) in list(five.items()):
        if not (P.YAW_RANGE[0] < yaw < P.YAW_RANGE[1] and P.PITCH_RANGE[0] < pitch < P.PITCH_RANGE[1]):
            print(f"{rec.name}: the {n} is outside the panorama ({yaw:.1f}, {pitch:.1f}) and can't be tapped: left out")
            del five[n]
    return bg, P.paint_colour(rec), ref, taps, five


def first_fit(rec: Path, bg: np.ndarray, pano: P.Pano, paint: str) -> tuple[P.PitchPose, str]:
    """The fit the engine had before anyone tapped."""
    for name in ("pitch_lines_only.json", "pitch_before_taps.json"):
        if (rec / "pitch" / name).exists():
            return P.pose_from_json(json.loads((rec / "pitch" / name).read_text())), name
    paint = "white" if paint == "auto" else paint
    return P.fit_pose(P.line_mask(bg, paint), pano, P.best_start(bg, pano, paint), verbose=False), "made here from the paint"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--noise-px", type=float, default=3.0)
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    pano = P.Pano()
    bg, paint, ref, taps, five = load(a.rec)
    mask = P.line_mask(bg, "white" if paint == "auto" else paint)
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    start, start_from = first_fit(a.rec, bg, pano, paint)
    sets = {"13 taps": taps, "4 corners": {n: p for n, p in five.items() if n in CORNERS}, "5 points": five}
    rows = [{"set": "reference", "stage": "", "seed": None, **score(ref, ref, taps, pano)},
            {"set": "first fit", "stage": "", "seed": None, **score(start, ref, taps, pano)}]
    fits = {"first fit": start}
    for name, pts in sets.items():
        for seed in [None, *range(a.seeds)]:
            moved = pts
            if seed is not None:
                rng = np.random.default_rng(seed)
                moved = {n: tuple(np.array(p) + rng.normal(0, a.noise_px * P.DEG_PER_PX, 2)) for n, p in pts.items()}
            cold_first, cold = fit(dist, pano, moved)
            warm = fit(dist, pano, moved, start)[1]
            for stage, pose in (("first fit+", warm), ("cold", cold), ("cold, points only", cold_first)):
                rows.append({"set": name, "stage": stage, "seed": seed, **score(pose, ref, taps, pano)})
                if seed is None and stage != "cold, points only":
                    fits[f"{name}, {stage}"] = pose
            print(f"  fitted {name}" + ("" if seed is None else f", moved (seed {seed})"), flush=True)

    print(f"\n{a.rec.name}: {len(taps)} tapped keypoints, {len(five)} of the five points in the panorama, paint {paint};"
          f" reference pitch {ref.L:.1f} x {ref.W:.1f} m, camera {ref.h:.2f} m up; first fit: {start_from}")
    print(f"{'':34s}{'taps px':>14s}{'ground m':>22s}{'pitch m':>16s}{'camera':>8s}")
    print(f"{'':34s}{'median/worst':>14s}{'median/90th/worst':>22s}")
    for r in rows:
        label = r["set"] + (f", {r['stage']}" if r["stage"] else "") + ("" if r["seed"] is None else f" ~{r['seed']}")
        print(f"{label:34s}{r['tapMedianPx']:7.1f}/{r['tapWorstPx']:6.1f}"
              f"{r['groundMedianM']:8.2f}/{r['ground90M']:6.2f}/{r['groundWorstM']:6.2f}"
              f"{r['lengthM']:9.1f} x{r['widthM']:5.1f}{r['heightM']:8.2f}")
    if a.bench is not None:
        bench = json.loads((a.bench / "benchmark.json").read_text())
        print(f"\nagainst {a.bench.name}'s traced markings (median / 90th percentile, panorama px):")
        res = {}
        with tempfile.TemporaryDirectory() as tmp:
            for label, pose in {"reference": ref, **fits}.items():
                pj = Path(tmp) / "pitch.json"
                pj.write_text(json.dumps(P.pose_json(pose)))
                res[label] = pitchbench.score(bench, pj, None, False)["markings"]
        groups = {}
        for g, members in pitchbench.GROUPS.items():
            groups[g] = {}
            for label, m in res.items():
                ms = [m[x] for x in members if x in m]
                if ms:
                    w = [x[2] for x in ms]
                    groups[g][label] = (float(np.average([x[0] for x in ms], weights=w)), float(np.average([x[1] for x in ms], weights=w)))
        print(f"{'':22s}" + "".join(f"{g[:15]:>16s}" for g in groups))
        for label in res:
            print(f"{label:22s}" + "".join(f"{'%5.1f /%6.1f' % groups[g][label] if label in groups[g] else '-':>16s}" for g in groups))
        rows.append({"set": "bench", "groups": groups})
    if a.json:
        a.json.write_text(json.dumps({"recording": a.rec.name, "firstFit": start_from, "points": len(five), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
