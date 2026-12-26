import io
import math

import numpy as np
import pytest
from PIL import Image

from slopdriver.geometry import best_fit, floor_scores, footprint, Lens, lens_scores, own_body, settled, upright_edges


def test_straight_ahead_and_sides():
    lens = Lens(hfov=100, height=.1)
    assert lens.floor_point(.5, .9, 4 / 3)[0] == pytest.approx(0)
    assert lens.floor_point(0, .5, 4 / 3)[0] == pytest.approx(50)
    assert lens.floor_point(1, .5, 4 / 3)[0] == pytest.approx(-50)
    assert Lens(hfov=160, model="fisheye").floor_point(0, .5, 4 / 3)[0] == pytest.approx(80)


def test_distance_matches_trigonometry_and_horizon():
    lens = Lens(hfov=90, height=.1)
    # Half-way down a square picture: tan(depression) = 0.5
    assert lens.floor_point(.5, .75, 1)[1] == pytest.approx(.2)
    assert lens.floor_point(.5, .5, 1)[1] == math.inf
    near, far = (lens.floor_point(.5, y, 1)[1] for y in (.9, .6))
    assert near < far
    # Looking down makes the same pixel closer.
    assert Lens(hfov=90, height=.1, pitch=-10).floor_point(.5, .75, 1)[1] < .2


def panorama_view(lens, heading, pano, w=320, h=240):
    """Render what a camera facing `heading` (left positive) sees of a textured surround."""
    out = np.zeros((h, w), np.uint8)
    for j in range(h):
        for i in range(w):
            r, u, f = lens.ray((i + .5) / w, (j + .5) / h, w / h)
            yaw = math.degrees(math.atan2(-r, f)) + heading
            elev = math.degrees(math.atan2(u, math.hypot(r, f)))
            out[j, i] = pano[int((90 - elev) * 2) % pano.shape[0], int(yaw * 2) % pano.shape[1]]
    b = io.BytesIO()
    Image.fromarray(out).save(b, "JPEG", quality=92)
    return b.getvalue()


@pytest.mark.parametrize("hfov,model", [(66, "pinhole"), (102, "pinhole"), (150, "fisheye")])
@pytest.mark.parametrize("turn", [22, -30])
def test_lens_is_measured_from_a_turn(hfov, model, turn):
    rng = np.random.default_rng(3)
    coarse = Image.fromarray(rng.integers(0, 255, (45, 90), np.uint8)).resize((720, 360), Image.BICUBIC)
    pano, lens = np.asarray(coarse), Lens(hfov, model)
    got = best_fit([lens_scores(panorama_view(lens, 0, pano), panorama_view(lens, turn, pano), turn)])
    assert got is not None
    # What matters is that pointed-at pixels map to the right bearing.
    for x in (.3, .7):
        assert Lens(got[0], got[1]).floor_point(x, .5, 4 / 3)[0] == pytest.approx(
            lens.floor_point(x, .5, 4 / 3)[0], abs=3)


def test_blank_wall_measures_nothing():
    b = io.BytesIO()
    Image.new("L", (320, 240), 128).save(b, "JPEG")
    assert lens_scores(b.getvalue(), b.getvalue(), 20) is None
    assert lens_scores(b.getvalue(), b.getvalue(), 90) is None


def test_where_a_box_stands():
    lens = Lens(110, "pinhole", .1)
    points = footprint(lens, (.4, .3, .6, .7), 4 / 3)
    assert points[0][0] > 0 > points[-1][0] and .2 < points[8][1] < .3
    assert footprint(lens, (.4, .1, .6, .4), 4 / 3) == []            # not on the floor


def test_lens_settles_only_when_no_single_turn_decides_it():
    a, b, c = (146, "fisheye"), (173, "fisheye"), (60, "pinhole")
    good, bad = {a: .9, b: .1, c: .1}, {a: .1, b: .95, c: .1}
    assert settled([good] * 3) is None
    assert settled([good] * 4 + [bad]) == a
    assert settled([good, good, bad, bad]) is None


def floor_view(lens, x, heading, rug, w=320, h=240):
    """What a camera sees of a patterned floor from x metres further on."""
    ys, xs = np.mgrid[0:h, 0:w]
    right, up, fwd = lens.rays((xs + .5) / w, (ys + .5) / h, w / h)
    k = lens.height / np.maximum(-up, 1e-3)
    a = math.radians(heading)
    f, r = fwd * k * math.cos(a) + right * k * math.sin(a) + x, right * k * math.cos(a) - fwd * k * math.sin(a)
    out = np.where(up < -.03, rug[(f * 200).astype(int) % 500, (r * 200).astype(int) % 500], 90).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(out).save(b, "JPEG", quality=92)
    return b.getvalue()


@pytest.mark.parametrize("lens", [Lens(95, "fisheye", .10, 0), Lens(120, "fisheye", .2, -4), Lens(80, "pinhole", .07, 2)])
def test_camera_height_and_tilt_are_measured_from_a_drive(lens):
    rug = np.asarray(Image.fromarray(np.random.default_rng(1).integers(0, 255, (100, 100), np.uint8)).resize((500, 500), Image.BICUBIC))
    flat = Lens(lens.hfov, lens.model)
    drives = [floor_scores(floor_view(lens, 0, 0, rug), floor_view(lens, d, t, rug), d, t, flat) for d, t in ((.12, 0), (.2, 1.5), (.15, -2))]
    cm, tilt = best_fit(drives)
    assert abs(cm - lens.height * 100) <= 1 and abs(tilt - lens.pitch) <= 2


def test_pixels_undo_rays():
    for lens in (Lens(95, "fisheye", .1, 5), Lens(100, "pinhole", .1, -5)):
        x, y = np.array([.2, .5, .8]), np.array([.7, .6, .9])
        bx, by = lens.pixels(*lens.rays(x, y, 4 / 3), 4 / 3)
        assert np.allclose(bx, x) and np.allclose(by, y)


def room(rng, bars=True):
    """Random things in different light, with the rover's bars in front of them."""
    a = np.asarray(Image.fromarray(rng.integers(0, 255, (9, 12), np.uint8)).resize((320, 240), Image.BICUBIC)).copy()
    a = np.roll(a, rng.integers(0, 320), 1)
    if bars:
        light = int(rng.integers(60, 200))
        for y in range(240):
            a[y, :50 + y // 12] = light
            a[y, 265 - y // 20:] = light + 20
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG")
    return b.getvalue()


def test_own_bars_are_found_and_nothing_else():
    rng = np.random.default_rng(3)
    left, right = own_body([upright_edges(room(rng)) for _ in range(20)])
    assert abs(left[60] - 60 / 320) < .03 and abs(right[60] - 61 / 320) < .03
    assert own_body([upright_edges(room(rng, False)) for _ in range(20)]) == [None, None]
