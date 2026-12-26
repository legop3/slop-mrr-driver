import io
import math

import numpy as np
import pytest
from PIL import Image

from slopdriver.geometry import Lens, blocked_after, fit_lens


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
    got = fit_lens(panorama_view(lens, 0, pano), panorama_view(lens, turn, pano), turn)
    assert got is not None
    # What matters is that pointed-at pixels map to the right bearing.
    for x in (.3, .7):
        assert Lens(got[0], got[1]).floor_point(x, .5, 4 / 3)[0] == pytest.approx(
            lens.floor_point(x, .5, 4 / 3)[0], abs=3)


def test_blank_wall_measures_nothing():
    b = io.BytesIO()
    Image.new("L", (320, 240), 128).save(b, "JPEG")
    assert fit_lens(b.getvalue(), b.getvalue(), 20) is None
    assert fit_lens(b.getvalue(), b.getvalue(), 90) is None


def test_how_far_until_something_is_in_the_way():
    lens, aspect = Lens(110, "pinhole", .2), 4 / 3
    path = (.5, .6)
    assert blocked_after(lens, (.4, .3, .6, .7), path, aspect) < 1                # straight in front
    assert blocked_after(lens, (.0, .3, .1, .7), path, aspect) == math.inf        # far off to the side
    assert blocked_after(lens, (.4, .3, .6, .54), path, aspect) == math.inf       # well behind the spot
    assert blocked_after(lens, (.4, .1, .6, .4), path, aspect) == math.inf            # not on the floor
