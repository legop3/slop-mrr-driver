import math

import numpy as np
import pytest

from slopdriver.geometry import Lens
from slopdriver.revisit import Views, common, compare
from slopdriver.world import Odometry

RNG = np.random.default_rng(1)
ROOM = np.stack([RNG.uniform(-6, 6, 900), RNG.uniform(-6, 6, 900), RNG.uniform(0, 2.4, 900)], 1)       # points in a room
ROOM = np.where(np.hypot(*ROOM.T[:2])[:, None] < 2.5, ROOM * (3, 3, 1), ROOM)          # with open floor in the middle
WORDS = RNG.integers(0, 256, (900, 32), dtype=np.uint8)
LENSES = [Lens(128, "fisheye", .18, 10), Lens(158, "fisheye", .14, -4), Lens(95, "pinhole", .1, 0)]


def view(lens, x, y, heading, ahead=.14):
    """What a rover standing there gets to see of the room."""
    x, y = x + ahead * math.cos(heading), y + ahead * math.sin(heading)
    d = ROOM - (x, y, lens.height)
    ahead, left = d[:, 0] * math.cos(heading) + d[:, 1] * math.sin(heading), d[:, 1] * math.cos(heading) - d[:, 0] * math.sin(heading)
    u, v = lens.pixels(-left, d[:, 2], ahead, 4 / 3)
    ok = (ahead > .3) & (u > 0) & (u < 1) & (v > 0) & (v < 1)
    return np.stack([u, v], 1)[ok], WORDS[ok], 4 / 3


@pytest.mark.parametrize("lens", LENSES)
def test_two_pictures_tell_the_turn_and_the_way_with_any_camera(lens):
    votes, yaw, way, apart = compare(view(lens, 0, 0, 0), view(lens, .5, 0, math.radians(25)), lens)
    assert votes > 40 and abs(math.degrees(yaw) - 25) < 4 and abs(way) < math.radians(25) and apart > .04
    _, yaw, way, apart = compare(view(lens, 0, 0, 0), view(lens, 0, 0, math.radians(-30)), lens)
    assert abs(math.degrees(yaw) + 30) < 3


def test_the_points_two_pictures_share_are_the_same_spots():
    lens = LENSES[0]
    old, new = view(lens, 0, 0, 0), view(lens, .1, 0, math.radians(20))
    points = common(old, new, lens)
    word = lambda v, x, y: v[1][np.abs(v[0] - (x, y)).sum(1).argmin()]
    assert 30 < len(points) <= 80
    assert sum((word(old, a, b) == word(new, c, d)).all() for a, b, c, d in points) > .9 * len(points)
    assert common(old, view(lens, 0, 0, math.pi), lens) == []


def test_another_place_is_not_taken_for_this_one():
    assert Views().find(view(LENSES[0], 0, 0, 0), LENSES[0]) == []
    v = Views()
    v.settle(view(LENSES[0], 0, 0, 0), (0, 0, 0), [])
    assert v.find(view(LENSES[0], 0, 0, math.pi), LENSES[0]) == []


@pytest.mark.parametrize("lens", LENSES)
def test_slipping_wheels_are_found_out(lens):
    v = Views(.14)
    v.settle(view(lens, 0, 0, 0), (0, 0, 0), [])
    seen = view(lens, .1, 0, math.radians(12))
    x, y, h = v.settle(seen, (.1, 0, math.radians(60)), v.find(seen, lens))
    assert abs(math.degrees(h) - 12) < 5 and math.hypot(x - .1, y) < .2


def test_wheels_that_are_right_stay_right():
    lens, v = LENSES[0], Views(.14)
    for pose in ((0, 0, 0), (.4, 0, .2), (.8, .1, .1), (.4, .05, 0), (0, 0, 0)):
        seen = view(lens, *pose)
        x, y, h = v.settle(seen, pose, v.find(seen, lens))
        assert abs(h - pose[2]) < .07 and math.dist((x, y), pose[:2]) < .12


def test_shifting_keeps_what_it_moved_since():
    o = Odometry()
    o.move(1, 0)
    was = o.pose
    o.move(1, 0)
    o.shift(was, (1, 1, math.pi / 2))
    assert math.dist(o.pose[:2], (1, 2)) < .001 and abs(o.heading - math.pi / 2) < .001


def test_forgets_the_least_certain_view_when_it_has_too_many():
    import numpy as np
    from slopdriver.revisit import KEEP
    v = Views()
    for n in range(KEEP + 5):
        v.settle((np.zeros((3, 2)), np.ones(3)), (n * .5, 0, 0), [])
    assert len(v.kept) == KEEP
