# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
"""The pitch refitted with tapped keypoints (pitch.refit_with_taps), with no
footage: a made-up camera and pitch whose lines are painted into an empty
mask and whose keypoints are tapped a little off, as a finger is.

On rec8 the fit before the taps was far off (103 m long, camera 8 m up,
taps 327 px away) and the refit from it settled in the wrong place (113 x
65 m, taps up to 75 px off); from the pose the taps alone give it lands on
102 x 60 m, the worst tap 17 px.

That fit still had the camera 2.9 m up for 3.6 and its near touchline 200 px
from the paint in front of the cameras, where no tap is, and on another
sport's white line: the field's football lines are orange. The second half of
this file is the near touchline's stripe as an observation of its own
(pitch.near_stripe, tap_paint), on painted colour panoramas.

    cd processing && uv run --extra dev pytest tests/test_pitch_taps.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
import pitch as P  # noqa: E402

# rec8's mount as its taps have it: 3 m up, 4 m behind the near touchline of a 102 x 60 m pitch.
POSE = [0.2, -34.0, 3.0, 0.05, 0.01, -0.005, 102.0, 60.0, 1.0, 0.0, 0.0, 0.0]
# ... and a first fit as wrong as rec8's lines-only one.
WRONG = [3.0, -40.0, 8.0, 0.09, 0.10, 0.0, 113.0, 66.0, 1.0, 0.0, 0.0, 0.0]


def painted(pose: P.PitchPose):
    """(panorama, distance to the nearest paint) for the pose's lines."""
    pano = P.Pano()
    mask = np.zeros((pano.h, pano.w), np.uint8)
    a = pose.angles(P.pitch_lines(pose.L, pose.W, pose.k, step=0.02))
    x, y = pano.to_px(a[:, 0], a[:, 1])
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    mask[y[ok].round().astype(int), x[ok].round().astype(int)] = 255
    return pano, cv2.distanceTransform((cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8), cv2.DIST_L2, 5)


def tapped(pose: P.PitchPose, pano: P.Pano, names=None, off_px: float = 2.0) -> dict:
    rng = np.random.default_rng(1)
    tg = P.tap_targets(pose)
    obs = {}
    for n in names or tg:
        a = pose.angles(np.array([tg[n]]))[0]
        obs[n] = np.array(pano.to_px(a[0], a[1])) + rng.normal(0, off_px, 2)
    return obs


def test_a_first_fit_that_is_far_off_doesnt_hold_the_refit():
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    obs = tapped(true, pano)
    pose, start = P.refit_with_taps(dist, pano, WRONG, obs, verbose=False)
    e = P.tap_errors(pose, pano, obs)
    assert max(e.values()) < 8.0, (start, e)
    assert pose.L == pytest.approx(true.L, abs=1.5) and pose.W == pytest.approx(true.W, abs=1.5), start
    assert pose.h == pytest.approx(true.h, abs=0.3), start


def test_a_good_first_fit_is_refined_as_before():
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    obs = tapped(true, pano)
    near = np.array(POSE) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    pose, _ = P.refit_with_taps(dist, pano, near, obs, verbose=False)
    assert max(P.tap_errors(pose, pano, obs).values()) < 8.0
    assert pose.L == pytest.approx(true.L, abs=1.0) and pose.h == pytest.approx(true.h, abs=0.2)


def test_the_taps_alone_give_the_pitch_and_the_camera():
    true = P.PitchPose(POSE)
    pano = P.Pano()
    alone = P.fit_taps_alone(pano, WRONG, tapped(true, pano, off_px=0.0))
    assert alone.L == pytest.approx(true.L, abs=0.2) and alone.W == pytest.approx(true.W, abs=0.2)
    assert alone.h == pytest.approx(true.h, abs=0.05)


def test_too_few_taps_dont_stand_alone():
    """Corners don't say how big the pitch is; a few moved points aren't a pitch."""
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    corners = tapped(true, pano, ["left corner flag", "right corner flag", "halfway far end"])
    assert P.fit_taps_alone(pano, WRONG, corners) is None
    few = tapped(true, pano, ["left corner flag", "right corner flag", "left 18-yard front corner", "circle near crossing"])
    assert P.fit_taps_alone(pano, WRONG, few) is None
    near = np.array(POSE) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    assert P.refit_with_taps(dist, pano, near, few, verbose=False)[1] == "the current fit"


def test_a_post_base_is_held_to_its_goal_line():
    true = P.PitchPose(POSE)
    pano = P.Pano()
    a = true.angles(np.array([[-true.L / 2, -3.5]]))[0]
    obs = {**tapped(true, pano, off_px=0.0), "left near post base": np.array(pano.to_px(a[0], a[1]))}
    e = P.tap_errors(true, pano, obs)
    assert list(e)[-1] == "left near post base" and e["left near post base"] < 1.0
    assert P.tap_score(e) < 1.0 and P.tap_score({"x": float("nan")}) == float("inf")


# The near touchline's stripe. A camera 3.5 m up sees its touchline 4 m away leave the bottom of
# the panorama, as rec8's does.
HIGH = [0.2, -34.0, 3.5, 0.05, 0.01, -0.005, 102.0, 60.0, 1.0, 0.0, 0.0, 0.0]
ORANGE, WHITE, TURF = (31, 138, 255), (255, 255, 255), (50, 130, 45)


def field(*painted_poses, skip=()) -> np.ndarray:
    """A panorama of turf with each (pose, BGR colour)'s lines painted 7 px wide, less the markings in `skip`."""
    pano = P.Pano()
    bg = np.full((pano.h, pano.w, 3), TURF, np.uint8)
    for pose, colour in painted_poses:
        for i in range(len(P._elements(pose.L, pose.W, pose.k))):
            if i in skip:
                continue
            a = pose.angles(P.pitch_lines(pose.L, pose.W, pose.k, step=0.05, only=(i,)))
            x, y = pano.to_px(a[:, 0], a[:, 1])
            cv2.polylines(bg, [np.c_[x, y].round().astype(np.int32)], False, colour, 7, cv2.LINE_AA)
    return bg


def distance(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)


def test_the_stripe_is_found_from_the_flags_and_measured_by_direction():
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    obs = tapped(true, pano)
    near, halves = P.near_stripe(P.line_mask(field((true, WHITE))), pano, obs)
    assert halves["left"]["ok"] and halves["right"]["ok"], halves
    assert len(near) > 30 and near[:, 1].max() > 36.0           # down to the panorama's bottom edge
    assert np.abs(np.diff(near[near[:, 0] < 0, 0])).max() < 4.0  # evenly by yaw, not by metres
    assert P.near_line_errors(true, near)[1] < 4.0 and P.near_line_errors(true, near)[0] < 1.5
    # The camera 0.6 m lower: nothing a line 40 px from its paint would feel, and the taps are far away.
    low = P.PitchPose(np.array(HIGH) - [0, 0, 0.6, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert P.near_line_errors(low, near)[0] > 60.0
    # A pose standing on its own touchline isn't close to the stripe (no way out for a fit).
    on_it = P.PitchPose(np.array(HIGH) + [0, 4.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert P.near_line_errors(on_it, near)[0] > 100.0


def test_two_colours_of_line_and_the_wrong_one_nearer_the_first_fit():
    """rec8: football in orange, another sport in white whose sideline runs 2.5 m inside the
    touchline. The first fit sits on the white one."""
    true = P.PitchPose(HIGH)
    other = P.PitchPose(np.array(HIGH) + [0, 0, 0, 0, 0, 0, -6.0, -5.0, 0, 0, 0, 0])
    pano = P.Pano()
    bg = field((other, WHITE), (true, ORANGE))
    obs = tapped(true, pano)
    paint, near, info = P.tap_paint(bg, pano, obs, verbose=False)
    assert paint in ("yellow", "orange"), info   # the orange paint passes as both, as rec8's does
    assert not any(h["ok"] for h in info["white"].values()), info["white"]
    first = other.vector() + [0.3, -0.2, 0.1, 0.004, 0.0, 0.0, 0.5, 0.3, 0, 0, 0, 0]
    pose, start = P.refit_with_taps(distance(P.line_mask(bg, paint)), pano, first, obs, verbose=False, near=near)
    assert start.endswith("with the near touchline"), start
    assert P.near_line_errors(pose, near)[0] < 3.0
    assert pose.L == pytest.approx(true.L, abs=1.0) and pose.W == pytest.approx(true.W, abs=1.0)
    assert pose.h == pytest.approx(true.h, abs=0.2)
    # Fitted against white, as without a paint.json before: the white sideline holds the touchline.
    plain, _ = P.refit_with_taps(distance(P.line_mask(bg, "white")), pano, first, obs, verbose=False)
    assert P.near_line_errors(plain, near)[1] > 3 * P.near_line_errors(pose, near)[1]


def test_a_white_field_stays_white():
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    paint, near, _ = P.tap_paint(field((true, WHITE)), pano, tapped(true, pano), verbose=False)
    assert paint == "white" and near is not None


def test_a_near_touchline_far_from_the_first_fit_and_w3_stays_out():
    """The first fit has the camera too high and too far back: its near touchline is beyond the
    40 px the line term reaches."""
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    mask = P.line_mask(field((true, WHITE)))
    obs = tapped(true, pano)
    near, _ = P.near_stripe(mask, pano, obs)
    assert P.near_line_errors(P.PitchPose(WRONG), near)[0] > 60.0
    pose, start = P.refit_with_taps(distance(mask), pano, WRONG, obs, verbose=False, near=near)
    assert start.endswith("with the near touchline"), start
    assert P.near_line_errors(pose, near)[0] < 3.0 and max(P.tap_errors(pose, pano, obs).values()) < 8.0
    assert pose.h == pytest.approx(true.h, abs=0.15) and pose.L == pytest.approx(true.L, abs=1.0)
    assert pose.w3 == 0.0   # with the stripe in the fit w3 isn't free (rec8: 9.9 degrees on the wrong line)


def test_no_clean_stripe_and_the_refit_is_as_before():
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    obs = tapped(true, pano)
    # No near touchline painted (worn away), and one hidden by clutter along its length.
    bare = field((true, WHITE), skip=(P.NEAR_TOUCHLINE,))
    near, halves = P.near_stripe(P.line_mask(bare), pano, obs)
    assert near is None and not halves["left"]["ok"] and not halves["right"]["ok"]
    assert P.tap_paint(bare, pano, obs, verbose=False)[:2] == (None, None)
    cluttered = field((true, WHITE))
    a = true.angles(P.pitch_lines(true.L, true.W, step=1.0, only=(P.NEAR_TOUCHLINE,)))
    for x, y in zip(*pano.to_px(a[::2, 0], a[::2, 1])):
        cv2.circle(cluttered, (int(x), int(y)), 30, (20, 20, 20), -1)
    assert P.near_stripe(P.line_mask(cluttered), pano, obs)[0] is None
    # A flag that wasn't tapped: that half isn't looked for.
    one = {n: t for n, t in obs.items() if n != "left corner flag"}
    near, halves = P.near_stripe(P.line_mask(field((true, WHITE))), pano, one)
    assert halves["left"] == {"ok": False, "why": "flag not tapped"} and halves["right"]["ok"] and (near[:, 0] > 0).all()
    # Without a stripe the refit is the one from the lines and the taps, w3 free as before.
    dist = distance(P.line_mask(bare))
    near_start = np.array(HIGH) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    pose, start = P.refit_with_taps(dist, pano, near_start, obs, verbose=False, near=None)
    assert start in ("the current fit", "the taps alone")
    assert pose.vector() == pytest.approx(P.refit_with_taps(dist, pano, near_start, obs, verbose=False)[0].vector())


def test_a_stripe_the_taps_cant_agree_with_isnt_fitted():
    """rec6, rec9: the panorama's near edge and the taps can't both be met. The taps are kept."""
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    mask = P.line_mask(field((true, WHITE)))
    obs = tapped(true, pano)
    near, _ = P.near_stripe(mask, pano, obs)
    bent = near + np.c_[np.zeros(len(near)), 0.05 * (near[:, 1] - near[:, 1].min()) ** 1.5]  # 9 degrees at the bottom
    near_start = np.array(HIGH) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    pose, start = P.refit_with_taps(distance(mask), pano, near_start, obs, verbose=False, near=bent)
    assert start.endswith("without the near touchline"), start
    assert max(P.tap_errors(pose, pano, obs).values()) < 8.0


def test_a_stripe_the_fit_cant_reach_isnt_fitted_though_the_taps_stay_close():
    """rec9: every fit with the stripe ended 19 px from it. Only the taps getting worse turned it
    down; a fit as far from the stripe that cost the taps little would have been kept."""
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    mask = P.line_mask(field((true, WHITE)))
    obs = tapped(true, pano)
    near, _ = P.near_stripe(mask, pano, obs)
    zigzag = near + np.c_[np.zeros(len(near)), 0.5 * (-1.0) ** np.arange(len(near))]  # 17 px up, then down
    near_start = np.array(HIGH) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    pose, start = P.refit_with_taps(distance(mask), pano, near_start, obs, verbose=False, near=zigzag)
    assert start.endswith("without the near touchline"), start
    assert P.near_line_errors(pose, zigzag)[0] > P.NEAR_FIT_PX


def test_a_trial_pitch_of_negative_length_still_has_a_near_touchline():
    """rec8 with six taps: one step of a fit tried a pitch -19 m long, the line had no stretch left
    to measure to, and the taps command stopped with a traceback."""
    true = P.PitchPose(HIGH)
    line = np.array([[-60.0, 20.0], [-30.0, 36.0], [40.0, 33.0]])
    for length in (-19.4, 0.0, 1e-9):
        r = P.near_line_px(P.PitchPose([*HIGH[:6], length, *HIGH[7:]]), line)
        assert r.shape == (3,) and np.isfinite(r).all(), length
    assert np.abs(P.near_line_px(true, line)).max() < np.abs(r).max()  # and it isn't a good one


def test_the_same_fit_from_a_start_in_other_metres():
    """rec4cal's adopted map has its markings 1.034 times standard size: the same picture as a
    pitch that much smaller. Refitted from it the pitch came out 105.1 x 62.0 m, and 101.6 x 59.9 m
    when another start (markings at standard size) won."""
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    obs = tapped(true, pano)
    start = np.array(POSE) + [0.3, -0.4, 0.1, 0.004, 0.003, 0.0, 0.8, 0.5, 0, 0, 0, 0]
    scaled = start * [1.034, 1.034, 1.034, 1, 1, 1, 1.034, 1.034, 1.034, 1, 1, 1]
    assert P.unit_scale(scaled) == pytest.approx(start)
    a, b = (P.refit_with_taps(dist, pano, v, obs, verbose=False)[0] for v in (start, scaled))
    assert b.k == 1.0 and b.vector() == pytest.approx(a.vector(), abs=1e-3)


def stripe(bg: np.ndarray, pose: P.PitchPose, x0: float, x1: float, z: float, colour) -> None:
    """Paint a line along the pitch from x0 to x1 at z, 7 px wide."""
    xs = np.arange(x0, x1, 0.05)
    a = pose.angles(np.c_[xs, np.full_like(xs, z)])
    x, y = P.Pano().to_px(a[:, 0], a[:, 1])
    cv2.polylines(bg, [np.c_[x, y].round().astype(np.int32)], False, colour, 7, cv2.LINE_AA)


def test_white_clean_from_one_flag_only_doesnt_settle_the_colour():
    """White used to win with a clean stripe in either half. rec8's white (another sport's) is kept
    out by its straightness alone; a straighter one in one half would have sent the fit back to it."""
    true = P.PitchPose(HIGH)
    pano = P.Pano()
    obs = tapped(true, pano)
    # Orange football lines, and another sport's white line that ends at the left flag.
    bg = field((true, ORANGE))
    stripe(bg, true, -true.L / 2, -1.0, -true.W / 2 - 0.3, WHITE)
    paint, near, info = P.tap_paint(bg, pano, obs, verbose=False)
    assert info["white"]["left"]["ok"] and not info["white"]["right"]["ok"], info["white"]
    assert paint in ("yellow", "orange") and all(h["ok"] for h in info[paint].values()), info
    assert (near[:, 0] < 0).any() and (near[:, 0] > 0).any()
    # A white field with one half of its touchline worn away stays white, on the half it has ...
    worn = field((true, WHITE), skip=(P.NEAR_TOUCHLINE,))
    stripe(worn, true, -true.L / 2, -1.0, -true.W / 2, WHITE)
    paint, near, info = P.tap_paint(worn, pano, obs, verbose=False)
    assert paint == "white" and (near[:, 0] < 0).all(), info
    # ... and blue, whose finder catches white paint under a colour cast, is never chosen.
    assert "blue" not in info and "blue" not in P.TAP_PAINTS
    # No flag tapped: nothing to find a stripe from, and no colour masks are made.
    assert P.tap_paint(worn, pano, {n: t for n, t in obs.items() if "flag" not in n}, verbose=False) == (None, None, {})


def test_a_paint_json_whose_colour_has_no_stripe_is_obeyed_with_a_warning(tmp_path, capsys):
    """rec8 with {"paint": "white"}: the old wrong map, and "not straight" as the only word why."""
    import json

    true = P.PitchPose(HIGH)
    other = P.PitchPose(np.array(HIGH) + [0, 0, 0, 0, 0, 0, -6.0, -5.0, 0, 0, 0, 0])
    pano = P.Pano()
    out = tmp_path / "pitch"
    out.mkdir()
    cv2.imwrite(str(out / "background.png"), field((other, WHITE), (true, ORANGE)))
    taps = {n: {"yaw": P.YAW_RANGE[0] + x * P.DEG_PER_PX, "pitch": P.PITCH_RANGE[0] + y * P.DEG_PER_PX}
            for n, (x, y) in tapped(true, pano).items()}
    (out / "taps.json").write_text(json.dumps(taps))
    first = other.vector() + [0.3, -0.2, 0.1, 0.004, 0.0, 0.0, 0.5, 0.3, 0, 0, 0, 0]
    (out / "pitch.json").write_text(json.dumps(P.pose_json(P.PitchPose(first))))
    (out / "paint.json").write_text(json.dumps({"paint": "white"}))
    P.taps_main(tmp_path)
    said = capsys.readouterr().out
    assert "WARNING: no clean near touchline in white, but" in said and "paint: white (pitch/paint.json)" in said
    assert json.loads((out / "paint.json").read_text()) == {"paint": "white"}
    assert json.loads((out / "pitch.json").read_text())["fittedWith"] == "lines+taps"


# ------------------------------------------------ the pitch check's five points
# The four corners and one point on the halfway line near the cameras (pitch.FIVE_POINTS). Corners
# don't say how big the pitch is, so the size comes from the boxes and the circle on the paint.

def five(pose: P.PitchPose, pano: P.Pano, off_px: float = 2.0, halfway_z: float = -12.0) -> dict:
    obs = tapped(pose, pano, P.CORNER_TAPS, off_px)
    a = pose.angles(np.array([[0.0, halfway_z]]))[0]
    obs[P.HALFWAY_TAP] = np.array(pano.to_px(a[0], a[1]))
    return obs


def test_five_points_give_the_pitch_from_a_first_fit_that_is_far_off():
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    obs = five(true, pano)
    assert not P.taps_sized(obs)
    pose, start = P.refit_with_taps(dist, pano, WRONG, obs, verbose=False)
    assert start == "the taps alone"
    assert max(P.tap_errors(pose, pano, obs).values()) < 8.0
    assert pose.L == pytest.approx(true.L, abs=1.5) and pose.W == pytest.approx(true.W, abs=1.5)
    assert pose.h == pytest.approx(true.h, abs=0.3)


def test_the_halfway_point_may_be_anywhere_on_its_line():
    true = P.PitchPose(POSE)
    pano = P.Pano()
    for z in (-25.0, -12.0, 3.0):
        obs = five(true, pano, off_px=0.0, halfway_z=z)
        assert P.tap_errors(true, pano, obs)[P.HALFWAY_TAP] < 0.05
    a = true.angles(np.array([[1.0, -12.0]]))[0]  # a metre along the pitch from the line, 12 m in
    obs[P.HALFWAY_TAP] = np.array(pano.to_px(a[0], a[1]))
    assert P.tap_errors(true, pano, obs)[P.HALFWAY_TAP] > 20.0


def test_a_smaller_pitch_under_a_lower_camera_isnt_taken_for_it():
    """Camera and pitch shrunk together put the corners where they were (rec9 with its points moved
    3 px: 92 x 55 m, camera 2.6 m up for 6.2). The boxes and circle don't shrink."""
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    small = true.vector()
    small[[0, 1, 2, 6, 7]] *= 0.85
    obs = five(true, pano, off_px=0.0)
    assert max(P.tap_errors(P.PitchPose(small), pano, obs).values()) < 0.5
    assert P.sized_off_paint(dist, pano, P.PitchPose(small)) > P.sized_off_paint(dist, pano, true) + 5.0
    alone = P.fit_taps_alone(pano, small, obs, dist)
    assert alone.L == pytest.approx(true.L, abs=2.0) and alone.h == pytest.approx(true.h, abs=0.2)


def test_three_corners_dont_stand_alone():
    true = P.PitchPose(POSE)
    pano, dist = painted(true)
    obs = five(true, pano)
    del obs["far right corner flag"]
    assert P.fit_taps_alone(pano, WRONG, obs, dist) is None
    assert P.fit_taps_alone(pano, WRONG, five(true, pano)) is None  # nor four with no paint to size them by


def test_the_check_asks_for_five_points():
    true = P.PitchPose(POSE)
    fit, off = P.review_points(true)
    assert list(fit) == list(P.FIVE_POINTS) and off == []
    pano = P.Pano()
    obs = {n: np.array(pano.to_px(p["yaw"], p["pitch"])) for n, p in fit.items()}
    assert max(P.tap_errors(true, pano, obs).values()) < 0.1  # each is where the fit has it, the halfway point on its line
    assert fit[P.HALFWAY_TAP]["pitch"] <= P.PITCH_RANGE[1] - P.HALFWAY_ABOVE_BOTTOM_DEG + 0.01


def test_a_corner_off_the_picture_is_offered_at_its_edge_with_the_older_keypoints():
    """rec8: the stitch tipped forward, both far corners above the panorama's top edge."""
    tipped = P.PitchPose([*POSE[:4], 0.10, *POSE[5:]])
    fit, off = P.review_points(tipped)
    assert set(off) == {"far left corner flag", "far right corner flag"}
    for n in off:
        assert fit[n]["pitch"] == pytest.approx(P.PITCH_RANGE[0] + P.EDGE_MARGIN_DEG)
    assert "left 18-yard front corner" in fit and "circle near crossing" in fit
    # ... and so are they when the last answer said a corner couldn't be seen
    fit, off = P.review_points(P.PitchPose(POSE), unseen=["far left corner flag"])
    assert off == [] and "right 6-yard front corner" in fit


def goals_dt(pose: P.PitchPose, pano: P.Pano, width: float) -> np.ndarray:
    """Distance to white structure on dark turf with a goal frame at each end."""
    bg = np.full((pano.h, pano.w, 3), (40, 90, 40), np.uint8)
    for side in (-1, 1):
        a = pose.angles3(*P.goal_frame(side * pose.L / 2, 0.0, width, width / 3, step=0.02))
        x, y = pano.to_px(a[:, 0], a[:, 1])
        for xi, yi in zip(x.round().astype(int), y.round().astype(int)):
            cv2.circle(bg, (int(xi), int(yi)), 1, (255, 255, 255), -1)
    return cv2.distanceTransform((P.white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)


def outline(pose: P.PitchPose):
    """(panorama, distance to paint) for a pitch with no boxes or circle: its outline and halfway line."""
    pano = P.Pano()
    mask = np.zeros((pano.h, pano.w), np.uint8)
    a = pose.angles(P.pitch_lines(pose.L, pose.W, pose.k, step=0.02, only=(0, 1, 2, 3, 4)))
    x, y = pano.to_px(a[:, 0], a[:, 1])
    ok = (x >= 0) & (x < pano.w - 1) & (y >= 0) & (y < pano.h - 1)
    mask[y[ok].round().astype(int), x[ok].round().astype(int)] = 255
    return pano, cv2.distanceTransform((cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8), cv2.DIST_L2, 5)


def test_a_pitch_with_no_boxes_is_sized_by_its_goals():
    """Five points and an outline say nothing of the size (rec8, where the paint of several sports said
    as little: 68 x 40 m for 101 x 60). Full-size goals do."""
    true = P.PitchPose(POSE)
    pano, dist = outline(true)
    obs = five(true, pano)
    plain, _ = P.refit_with_taps(dist, pano, WRONG, obs, verbose=False)
    pose, start = P.refit_with_taps(dist, pano, WRONG, obs, verbose=False, goal_dt=goals_dt(true, pano, 7.32))
    said = f"{start}: {pose.L:.1f} x {pose.W:.1f} m, camera {pose.h:.2f} m up; without the goals {plain.L:.1f} m"
    assert "goals" in start, said
    assert pose.L == pytest.approx(true.L, rel=0.04) and pose.h == pytest.approx(true.h, rel=0.05), said
    assert max(P.tap_errors(pose, pano, obs).values()) < 8.0, said
    assert abs(plain.L - true.L) > abs(pose.L - true.L) or "agree" in start, said


def test_goals_size_a_fit_that_came_out_far_too_big_or_small():
    """Nothing holds the size of a fit from an outline and five points: the same start gave 132 m on a
    Mac and 237 m on Linux, and at 237 m the goals were wider than any width looked for."""
    true = P.PitchPose(POSE)
    pano = P.Pano()
    dt = goals_dt(true, pano, 7.32)
    for k in (2.33, 1.3, 0.4):
        f, gw, seen = P.size_by_goals(dt, pano, P.PitchPose(P.grown(true.vector(), k)), "11v11")
        assert gw == 7.32 and f * k == pytest.approx(1.0, rel=0.04), (k, f)
        assert seen == pytest.approx(7.42 * k, rel=0.04)


def test_a_nine_a_side_pitch_is_fitted_by_its_outline_and_sized_by_its_goals():
    true = P.PitchPose([0.1, -25.0, 4.0, 0.04, 0.02, -0.005, 70.0, 45.0, 1.0, 0.0, 0.0, 0.0])
    pano, dist = outline(true)
    obs = five(true, pano, halfway_z=-10.0)
    start_v = [2.0, -30.0, 6.0, 0.08, 0.06, 0.0, 100.0, 60.0, 1.0, 0.0, 0.0, 0.0]
    pose, start = P.refit_with_taps(dist, pano, start_v, obs, verbose=False, goal_dt=goals_dt(true, pano, 6.4), fmt="9v9")
    assert "goals" in start, start
    assert pose.L == pytest.approx(70.0, rel=0.05) and pose.W == pytest.approx(45.0, rel=0.05)
    assert pose.h == pytest.approx(true.h, rel=0.06)
    # ... and with no goals in the picture its size is said not to be known
    nothing = np.full_like(dist, 99.0)
    _, start = P.refit_with_taps(dist, pano, start_v, obs, verbose=False, goal_dt=nothing, fmt="9v9")
    assert start.endswith("size not known")
