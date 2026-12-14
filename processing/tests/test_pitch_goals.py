# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
"""Goals stay with the pitch map they are drawn on, and are measured on the part
of them the panorama shows (processing/spikes/pitch.py).

No footage: a made-up camera and pitch, with goal frames painted into an
empty panorama.

    cd processing && uv run --extra dev pytest tests/test_pitch_goals.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))

cv2 = pytest.importorskip("cv2")
import pitch as P  # noqa: E402

# rec7's mount, roughly: 6.4 m up, 4 m behind the near touchline of a 102 x 60 m pitch.
POSE = [0.0, -34.0, 6.4, 0.05, 0.06, -0.01, 102.0, 60.0, 1.0, 0.0, 0.0, 0.0]


def panorama(pose: P.PitchPose, goals: dict[int, tuple[float, float]]):
    """Dark turf with a white goal frame (centre z, width) on each given end's goal line."""
    pano = P.Pano()
    bg = np.full((pano.h, pano.w, 3), (40, 90, 40), np.uint8)
    for side, (z0, w) in goals.items():
        a = pose.angles3(*P.goal_frame(side * pose.L / 2, z0, w, P.GOAL_H * min(1.0, w / P.GOAL_W), step=0.02))
        x, y = pano.to_px(a[:, 0], a[:, 1])
        for xi, yi in zip(x.round().astype(int), y.round().astype(int)):
            cv2.circle(bg, (int(xi), int(yi)), 1, (255, 255, 255), -1)
    return pano, bg, np.zeros((pano.h, pano.w), np.uint8)


def post_tap(pose: P.PitchPose, side: int, z: float) -> dict:
    yaw, pitch = pose.angles(np.array([[side * pose.L / 2, z]]))[0]
    return {"yaw": float(yaw), "pitch": float(pitch)}


def test_rejected_goals_follow_the_pitch_that_is_kept():
    """rec7 in the app: goals found under a 128 m trial pitch were written at +-64 m and drawn
    on the 107 m pitch that was kept, 10 m past its goal lines."""
    trial, kept = P.PitchPose([*POSE[:6], 128.0, 68.0, *POSE[8:]]), P.PitchPose(POSE)
    found = [{"side": s, "x": s * 64.0, "z": 0.0, "width": 5.2, "height": 1.73, "valid": False} for s in (-1, 1)]
    got = P.goals_in(found, trial, kept)
    for g0, g in zip(found, got):
        seen = trial.angles(np.array([[g0["x"], g0["z"] - 2.6], [g0["x"], g0["z"] + 2.6]]))
        drawn = kept.angles(np.array([[g["x"], g["z"] - g["width"] / 2], [g["x"], g["z"] + g["width"] / 2]]))
        assert np.abs(seen - drawn).max() < 0.05, (g0, g)  # degrees: where it was seen
        assert g["valid"] is False and g["side"] == g0["side"]
    assert P.goals_in(found, kept, kept)[0]["x"] == -64.0  # same pose: unchanged


@pytest.mark.parametrize("width", [7.32, 4.88])
def test_a_tapped_post_sets_its_goals_place_and_width(width):
    pose = P.PitchPose(POSE)
    pano, bg, mask = panorama(pose, {-1: (0.0, width), 1: (0.0, width)})
    # taps a little off the posts, as a finger is
    taps = {"left near post base": post_tap(pose, -1, -width / 2 + 0.1),
            "right near post base": post_tap(pose, 1, -width / 2 - 0.1)}
    goals = P.goals_on_lines(bg, mask, pano, pose, taps)
    for g in goals:
        assert g["valid"] and g["from"] == "tap+frame", g
        assert g["x"] == pytest.approx(g["side"] * pose.L / 2, abs=0.01)  # on the goal line
        assert g["width"] == pytest.approx(width, abs=0.15), g
        assert abs(g["z"]) <= 0.2, g


def test_goals_without_taps_are_found_on_the_goal_lines():
    pose = P.PitchPose(POSE)
    pano, bg, mask = panorama(pose, {-1: (0.4, 7.32), 1: (-0.3, 7.32)})
    left, right = P.goals_on_lines(bg, mask, pano, pose, {})
    assert left["valid"] and right["valid"] and left["from"] == right["from"] == "frame"
    assert (left["width"], right["width"]) == (7.32, 7.32)
    assert left["z"] == pytest.approx(0.4, abs=0.15) and right["z"] == pytest.approx(-0.3, abs=0.15)


def test_a_tapped_post_gives_the_goal_when_its_frame_cant_be_seen():
    pose = P.PitchPose(POSE)
    pano, bg, mask = panorama(pose, {})  # no goals to see
    goals = P.goals_on_lines(bg, mask, pano, pose, {"left near post base": post_tap(pose, -1, -3.66),
                                                    "right near post base": {"skipped": True}})
    left, right = goals
    assert left["valid"] and left["from"] == "tap"
    assert left["z"] == 0.0 and left["width"] == pytest.approx(7.32, abs=0.05)
    assert right["valid"] is False and "from" not in right


# rec8's mount, roughly: 3.6 m up and tipped down, so the far goals' bases are at the panorama's
# top (0.2-0.3 deg below its level) and their crossbars above its top edge.
LOW = [0.0, -33.5, 3.56, 0.07, 0.093, 0.03, 101.7, 60.0, 1.0, -1.13, -0.62, 0.0]


def white_dt(bg):
    return cv2.distanceTransform((P.white_structures(bg) == 0).astype(np.uint8), cv2.DIST_L2, 5)


def test_goals_whose_crossbars_are_above_the_panorama_keep_their_width():
    """rec8: ~30% of each 7.32 m frame in view (the lower posts). The part out of view was scored
    as far from white, so smaller frames wholly in view won: 5.49 m (rejected) and 5.8 m."""
    pose = P.PitchPose(LOW)
    pano, bg, mask = panorama(pose, {-1: (0.0, 7.32), 1: (0.0, 7.32)})
    taps = {"left near post base": post_tap(pose, -1, -3.66 + 0.1), "right near post base": post_tap(pose, 1, -3.66 - 0.1)}
    for found in (P.goals_on_lines(bg, mask, pano, pose, taps), P.goals_on_lines(bg, mask, pano, pose, {})):
        for g in found:
            assert g["valid"] and g["width"] == 7.32 and abs(g["z"]) <= 0.2, g
            assert 0.25 <= g["inViewShare"] < 0.5, g  # the crossbar wasn't seen: the height is the standard one
            assert g["frameToWhitePx"] < 1.0, g


def test_a_goal_fully_in_view_says_so_and_is_scored_as_before():
    pose = P.PitchPose(POSE)
    pano, bg, mask = panorama(pose, {-1: (0.0, 7.32), 1: (0.0, 5.49)})
    left, right = P.goals_on_lines(bg, mask, pano, pose, {})
    assert (left["width"], right["width"]) == (7.32, 5.49)
    assert left["inViewShare"] == right["inViewShare"] == 1.0
    # all of it in view: the mean over every point of the frame
    dt = white_dt(bg)
    a = pose.angles3(*P.goal_frame(51.0, 0.0, 6.0, 2.0, step=0.2))
    x, y = pano.to_px(a[:, 0], a[:, 1])
    every = np.minimum(dt[y.round().astype(int), x.round().astype(int)], 8).mean()
    assert P.frame_fit(dt, pano, pose, 51.0, 0.0, 6.0, 2.0)[0] == pytest.approx(every, abs=0.3)


def test_a_frame_with_one_post_out_of_view_is_not_scored():
    """Scored on what is in view alone, a frame with one post on white and the other out of sight
    would be a perfect fit on a third of the points: better than any frame with both posts seen."""
    pose = P.PitchPose([50.5, -2.0, 3.0, 0.0, 0.0, 0.0, 102.0, 60.0, 1.0, 0.0, 0.0, 0.0])  # beside the right goal
    pano, bg, _ = panorama(pose, {1: (0.0, 7.32)})
    near, far = pose.angles(np.array([[51.0, -3.66], [51.0, 3.66]]))
    assert abs(near[0]) > 100 and abs(far[0]) < 100  # the near post is behind the camera's view
    d, share = P.frame_fit(white_dt(bg), pano, pose, 51.0, 0.0, 7.32, 2.44)
    assert share >= P.GOAL_MIN_IN_VIEW and d == float("inf")


def test_a_frame_out_of_view_is_not_scored():
    pose = P.PitchPose(LOW)
    pano, bg, _ = panorama(pose, {})
    d, share = P.frame_fit(white_dt(bg), pano, pose, -90.0, 0.0, 7.32, 12.0)  # 12 m tall: nearly all above the top edge
    assert share < P.GOAL_MIN_IN_VIEW and d == float("inf")


def test_a_post_tapped_off_the_goal_line_is_placed_along_it_by_the_panorama():
    """rec8's left post: the tap was 4 px off the goal line, and where its ray met the ground was
    1.1 m along the line from the post (seen at a grazing angle), so no frame fitted."""
    pose = P.PitchPose(LOW)
    pano, bg, mask = panorama(pose, {-1: (0.0, 7.32), 1: (0.0, 7.32)})
    taps = {}
    for side, e in ((-1, "left"), (1, "right")):
        a = pose.angles(np.array([[side * pose.L / 2, -3.66], [side * pose.L / 2, -3.16]]))
        px = np.array(pano.to_px(a[:, 0], a[:, 1])).T
        along = (px[1] - px[0]) / np.linalg.norm(px[1] - px[0])
        tx, ty = px[0] + 4.0 * np.array([-along[1], along[0]])  # 4 px square off the line
        tap = {"yaw": float(tx * P.DEG_PER_PX + P.YAW_RANGE[0]), "pitch": float(ty * P.DEG_PER_PX + P.PITCH_RANGE[0])}
        by_ray = float(pose.to_pitch(np.array([tap["yaw"]]), np.array([tap["pitch"]]))[0, 1])
        assert abs(by_ray + 3.66) > 0.5  # the old way: outside what a tap is allowed (POST_TAP_M)
        assert P.post_on_goal_line(pose, pano, side, tap) == pytest.approx(-3.66, abs=0.05)
        taps[f"{e} near post base"] = tap
    for g in P.goals_on_lines(bg, mask, pano, pose, taps):
        assert g["valid"] and g["from"] == "tap+frame" and g["width"] == 7.32, g
        assert abs(g["z"]) <= 0.1, g


def test_a_crossbar_drawn_a_little_low_doesnt_lose_to_a_smaller_frame():
    """rec6's left goal: 6.1 x 2.03 m, valid, with its far post on a back stay and its bar on the
    net, against 7.32 m whose bar the model drew just under the real one (2.44 m is the height
    under the bar, and the map's heights at a far end are a few percent out)."""
    pose = P.PitchPose(POSE)
    pano, bg, mask = panorama(pose, {})
    x0 = -pose.L / 2
    for z0, w, h in ((0.0, 7.32, 2.54), (-3.66 + 3.05, 6.1, 2.03)):  # the goal, and a stay and net from its near post
        a = pose.angles3(*P.goal_frame(x0, z0, w, h, step=0.02))
        for xi, yi in zip(*(c.round().astype(int) for c in pano.to_px(a[:, 0], a[:, 1]))):
            cv2.circle(bg, (int(xi), int(yi)), 1, (255, 255, 255), -1)
    left = P.goals_on_lines(bg, mask, pano, pose, {"left near post base": post_tap(pose, -1, -3.66)})[0]
    assert left["valid"] and (left["width"], left["height"]) == (7.32, 2.44) and abs(left["z"]) <= 0.1, left
    assert left["frameToWhitePx"] < 1.0, left


# ------------------------------------------------------- the pitch sized by its goals
# Corners and touchlines fit a pitch of any size; the goals are of a size the game's format gives.

def test_the_goals_width_is_read_in_the_maps_own_metres():
    true = P.PitchPose(POSE)
    pano, bg, _ = panorama(true, {-1: (0.0, 7.32), 1: (0.0, 7.32)})
    dt = white_dt(bg)
    w, px, n = P.goal_width_seen(dt, pano, true)
    assert n == 2 and w == pytest.approx(7.32, abs=0.25) and px < 1.0
    small = P.PitchPose(P.grown(true.vector(), 0.7))  # the same picture from a pitch and camera 0.7 times the size
    assert P.goal_width_seen(dt, pano, small)[0] == pytest.approx(0.7 * 7.32, abs=0.25)
    f, gw, seen = P.size_by_goals(dt, pano, small, "11v11")
    assert gw == 7.32 and f * small.L == pytest.approx(true.L, rel=0.04)


def test_the_format_says_which_goal_it_is():
    """A 9-a-side pitch 70 m long with 6.4 m goals, taken at first for 100 m: 11v11 has no pitch that
    short for 7.32 m goals; 9v9 takes its 6.4 m goal, and not the 4.88 m one that would leave it 54 m."""
    true = P.PitchPose([0.0, -24.0, 4.5, 0.03, 0.05, 0.0, 70.0, 45.0, 1.0, 0.0, 0.0, 0.0])
    pano, bg, _ = panorama(true, {-1: (0.0, 6.4), 1: (0.0, 6.4)})
    dt = white_dt(bg)
    guess = P.PitchPose(P.grown(true.vector(), 100.0 / 70.0))
    f, gw, _ = P.size_by_goals(dt, pano, guess, "9v9")
    assert gw == 6.40 and f * guess.L == pytest.approx(70.0, rel=0.05)
    assert P.size_by_goals(dt, pano, guess, "11v11") is None  # 7.32 m goals would make it 80 m: not an 11v11 pitch


def test_no_goals_no_size():
    true = P.PitchPose(POSE)
    pano, bg, _ = panorama(true, {})
    assert P.goal_width_seen(white_dt(bg), pano, true) is None
    assert P.size_by_goals(white_dt(bg), pano, true, "11v11") is None
