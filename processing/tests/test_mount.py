"""The mount check (follow.split_stretches): one calibration is for one position of the mount."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes"))
import follow  # noqa: E402


def scene() -> np.ndarray:
    rng = np.random.default_rng(3)
    im = np.full((700, 1400), 60, np.uint8)
    for _ in range(260):
        x, y = int(rng.integers(40, 1360)), int(rng.integers(40, 660))
        cv2.rectangle(im, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), int(rng.integers(90, 255)), -1)
    return cv2.GaussianBlur(im, (0, 0), 1.0)


SIFT = cv2.SIFT_create(nfeatures=1500)
SCENE = scene()


def view(dx: float, blank: bool = False):
    """A phone's features with the mount turned by dx px (at MOUNT_W)."""
    if blank:
        return ((), None)
    return SIFT.detectAndCompute(SCENE[80:620, int(200 + dx):int(200 + dx) + 960], None)


def feats(shifts, secondary=None):
    return [{"main": view(a), "secondary": view(b)} for a, b in zip(shifts, secondary or shifts)]


def test_a_mount_that_stands_still_is_one_stretch():
    t = [60.0 * i for i in range(8)]
    assert follow.split_stretches(t, feats([0, 1, 0, 1, 2, 0, 1, 0]), 480.0) == [[0.0, 480.0]]


def test_a_turned_mount_splits_the_game_where_it_turned():
    """rec8: both views 55 px (at 960) to the side from 6.6 minutes in."""
    t = [60.0 * i for i in range(10)]
    got = follow.split_stretches(t, feats([0, 0, 0, 0, 55, 55, 56, 55, 55, 55]), 600.0)
    assert got == [[0.0, 210.0], [210.0, 600.0]]


def test_one_phone_moving_is_enough():
    t = [60.0 * i for i in range(6)]
    got = follow.split_stretches(t, feats([0] * 6, secondary=[0, 0, 0, 12, 12, 12]), 360.0)
    assert got == [[0.0, 150.0], [150.0, 360.0]]


def test_a_knock_the_mount_swings_back_from_is_not_a_move():
    t = [60.0 * i for i in range(7)]
    assert follow.split_stretches(t, feats([0, 0, 40, 0, 0, 1, 0]), 420.0) == [[0.0, 420.0]]


def test_a_look_with_nothing_to_compare_is_passed_over():
    t = [60.0 * i for i in range(6)]
    f = feats([0, 0, 0, 0, 0, 0])
    f[2] = {"main": view(0, blank=True), "secondary": view(0, blank=True)}
    assert follow.split_stretches(t, f, 360.0) == [[0.0, 360.0]]


def test_a_phone_still_in_hand_at_the_start_is_its_own_stretch():
    """rec8's first look is at someone's shirt: nothing later has anything in common with it."""
    t = [60.0 * i for i in range(7)]
    f = feats([0, 0, 0, 0, 55, 55, 55])
    hand = cv2.GaussianBlur(np.random.default_rng(9).integers(0, 255, (540, 960), np.uint8), (0, 0), 3)
    f[0] = {"main": SIFT.detectAndCompute(hand, None), "secondary": SIFT.detectAndCompute(hand[::-1].copy(), None)}
    assert follow.split_stretches(t, f, 420.0) == [[0.0, 30.0], [30.0, 210.0], [210.0, 420.0]]


def test_floodlit_turf_counts_as_turf_and_its_grain_is_not_paint():
    """rec8: turf of hue 25 and little saturation, glinting; a white line across it."""
    rng = np.random.default_rng(1)
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    hsv[..., 0], hsv[..., 1] = 25, 60
    hsv[..., 2] = np.clip(120 + rng.normal(0, 22, (1080, 1920)), 0, 255)
    bg = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.line(bg, (200, 300), (1700, 800), (235, 235, 235), 5)
    assert follow.turf_mask(bg).mean() > 0.9
    p = follow.paint_lines(bg)
    assert len(p) > 800
    d = np.abs((p[:, 1] - 300) - (p[:, 0] - 200) * 500 / 1500) / np.hypot(1, 500 / 1500)
    assert (d < 6).mean() > 0.95


def test_daylight_grass_is_found_as_before_and_a_grey_car_park_is_not_turf():
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    hsv[..., 0], hsv[..., 1], hsv[..., 2] = 55, 140, 130
    bg = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.line(bg, (200, 300), (1700, 800), (240, 240, 240), 5)
    assert len(follow.paint_lines(bg)) > 800
    grey = np.full((1080, 1920, 3), 120, np.uint8)
    cv2.line(grey, (200, 300), (1700, 800), (240, 240, 240), 5)
    assert follow.turf_mask(grey).mean() < 0.01 and len(follow.paint_lines(grey)) == 0
