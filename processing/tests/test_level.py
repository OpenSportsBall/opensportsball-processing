# SPDX-FileCopyrightText: 2026 The OpenSportsBall Authors
# SPDX-License-Identifier: AGPL-3.0-only
"""The stitch levelled to the phones' gravity sensors (follow.level), on a
made-up mount: two phones whose tilt and roll are known, in a world frame
tipped the way a stitcher leaves it. rec8's stitch was tipped 4.6 deg
forward, which put the far corners above the pitch panorama's top edge.

    cd processing && uv run --extra dev pytest tests/test_level.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))
import follow  # noqa: E402
import jointfit  # noqa: E402

DOWN = np.array([0.0, 1.0, 0.0])
MAIN = {"pitchDeg": -10.2, "rollDeg": 3.1, "uprightRotationDeg": 0}
SECONDARY = {"pitchDeg": -10.7, "rollDeg": -2.7, "uprightRotationDeg": 0}


def _lock(o, reason="settled"):
    return {"reason": reason, "orientation": o}


def _mount(tip_deg=(4.6, 0.0, 1.2)):
    """Main and Secondary 80 deg apart as the sensors have them, then the whole frame tipped."""
    tip = cv2.Rodrigues(np.radians(np.array(tip_deg, float)))[0]
    cams = [follow.Camera(776.0, 960.0, 540.0, 0.0, 0.0, tip @ jointfit.rough_rotation(yaw, o["pitchDeg"], o["rollDeg"]))
            for yaw, o in ((40.0, MAIN), (-40.0, SECONDARY))]
    return cams[0], cams[1]


def _down_in_frame(cam):
    """The world's down as this camera's frame has it."""
    return cam.R.T @ DOWN


def _sensed(o):
    return jointfit.rough_rotation(0.0, o["pitchDeg"], o["rollDeg"]).T @ DOWN


def test_levelled_to_both_phones():
    cm, cs = _mount()
    devs = {"main": {"settingsLocks": [_lock(MAIN)]}, "secondary": {"settingsLocks": [_lock(SECONDARY)]}}
    lm, ls, info = follow.level(cm, cs, devs)
    assert info["from"] == ["main", "secondary"]
    assert info["turnDeg"] == pytest.approx(np.degrees(np.linalg.norm(np.radians([4.6, 0.0, 1.2]))), abs=0.05)
    assert info["forwardDeg"] == pytest.approx(4.6, abs=0.1)
    np.testing.assert_allclose(_down_in_frame(lm), _sensed(MAIN), atol=1e-6)
    np.testing.assert_allclose(_down_in_frame(ls), _sensed(SECONDARY), atol=1e-6)
    # The phones keep their places against each other, and the lenses are untouched.
    np.testing.assert_allclose(lm.R.T @ ls.R, cm.R.T @ cs.R, atol=1e-9)
    assert lm.ref[:5] == cm.ref[:5] and ls.ref[:5] == cs.ref[:5]


def test_the_middle_of_the_view_stays_ahead():
    cm, cs = _mount()
    devs = {"main": {"settingsLocks": [_lock(MAIN)]}, "secondary": {"settingsLocks": [_lock(SECONDARY)]}}
    lm, ls, _ = follow.level(cm, cs, devs)
    between = lm.R[:, 2] + ls.R[:, 2]
    assert abs(np.degrees(np.arctan2(between[0], between[2]))) < 0.5


def test_a_level_stitch_is_left_alone():
    cm, cs = _mount(tip_deg=(0.0, 0.0, 0.0))
    devs = {"main": {"settingsLocks": [_lock(MAIN)]}, "secondary": {"settingsLocks": [_lock(SECONDARY)]}}
    lm, ls, info = follow.level(cm, cs, devs)
    assert info["turnDeg"] == pytest.approx(0.0, abs=0.01)
    np.testing.assert_allclose(lm.R, cm.R, atol=1e-6)


def test_one_reading_in_the_hand_is_outvoted():
    """rec9's first lock was 2 deg off the others; the median takes the mount's."""
    cm, cs = _mount()
    off = {"pitchDeg": -14.0, "rollDeg": 8.0, "uprightRotationDeg": 0}
    devs = {"main": {"settingsLocks": [_lock(off), _lock(MAIN), _lock(MAIN)]}, "secondary": {}}
    lm, _, info = follow.level(cm, cs, devs)
    assert info["from"] == ["main"]
    np.testing.assert_allclose(_down_in_frame(lm), _sensed(MAIN), atol=1e-6)


def test_the_device_reading_is_not_used_when_there_are_locks():
    """rec8 Main's own `orientation` is from before it was on the mount: 44 deg down, on its side."""
    cm, cs = _mount()
    devs = {"main": {"orientation": {"pitchDeg": -44.2, "rollDeg": 40.9, "uprightRotationDeg": 90},
                     "settingsLocks": [_lock(MAIN)]},
            "secondary": {"orientation": {"pitchDeg": -15.9, "rollDeg": 11.2, "uprightRotationDeg": 0},
                          "settingsLocks": [_lock(SECONDARY)]}}
    lm, ls, info = follow.level(cm, cs, devs)
    assert info is not None
    np.testing.assert_allclose(_down_in_frame(lm), _sensed(MAIN), atol=1e-6)


def test_the_device_reading_serves_a_recording_without_locks():
    cm, cs = _mount()
    lm, _, info = follow.level(cm, cs, {"main": {"orientation": MAIN}, "secondary": {"orientation": SECONDARY}})
    assert info["from"] == ["main", "secondary"]
    np.testing.assert_allclose(_down_in_frame(lm), _sensed(MAIN), atol=1e-6)


def test_an_upside_down_phone_is_not_read():
    cm, cs = _mount()
    devs = {"main": {"settingsLocks": [_lock(MAIN)]},
            "secondary": {"settingsLocks": [_lock({**SECONDARY, "uprightRotationDeg": 180})]}}
    lm, _, info = follow.level(cm, cs, devs)
    assert info["from"] == ["main"]
    np.testing.assert_allclose(_down_in_frame(lm), _sensed(MAIN), atol=1e-6)


@pytest.mark.parametrize("devs", [
    {},                                                                                   # an old manifest
    {"main": {"settingsLocks": [_lock({**MAIN, "uprightRotationDeg": 180})]}},              # only upside down
    {"main": {"settingsLocks": [_lock(MAIN, reason="started")]}},                          # locked, but not settled
    {"main": {"settingsLocks": [_lock(MAIN)]},                                             # the phones disagree
     "secondary": {"settingsLocks": [_lock({"pitchDeg": -18.0, "rollDeg": -2.7, "uprightRotationDeg": 0})]}},
    {"main": {"settingsLocks": [_lock({"pitchDeg": -44.2, "rollDeg": 40.9, "uprightRotationDeg": 0})]}},  # too far to believe
])
def test_not_levelled_without_a_reading_to_trust(devs):
    cm, cs = _mount()
    lm, ls, info = follow.level(cm, cs, devs)
    assert info is None and lm is cm and ls is cs


def test_cameras_without_a_stitch_start_from_the_mounts_readings():
    """jointfit.py rough took the device's own reading: rec8 Main's would have aimed it 44 deg down."""
    manifest = {"devices": [
        {"role": "main", "model": "Google Pixel 11", "video": {"horizontalFovDeg": 103.6, "lens": "ultrawide", "width": 3840, "height": 2160},
         "orientation": {"pitchDeg": -44.2, "rollDeg": 40.9, "uprightRotationDeg": 90},
         "settingsLocks": [_lock(MAIN), _lock(MAIN), _lock({**MAIN, "pitchDeg": -14.0})]},
        {"role": "secondary", "model": "iPhone18,1", "video": {"horizontalFovDeg": 106.2, "lens": "ultrawide", "width": 3840, "height": 2160},
         "orientation": SECONDARY}]}
    j = jointfit.rough_cameras(manifest, "secondary", 80.0, None)
    for role, o in (("main", MAIN), ("secondary", SECONDARY)):
        np.testing.assert_allclose(np.array(j[role][5]).T @ DOWN, _sensed(o), atol=1e-9)
