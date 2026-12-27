import math

import pytest

from slopdriver.world import MM_PER_COUNT, Contacts, Floor, Near, Odometry, Place, angle_words, direction, colour_name


def enc(l, r):
    return {"encoderCountsLeft": l, "encoderCountsRight": r}


def test_encoders_straight_and_turn():
    o = Odometry(.235)
    o.update(enc(0, 0))
    o.update(enc(1000, 1000))
    assert o.x == pytest.approx(MM_PER_COUNT) and o.heading == 0
    quarter = math.pi / 2 * .235 / 2 * 1000 / MM_PER_COUNT
    o.update(enc(1000 - round(quarter), 1000 + round(quarter)))
    assert math.degrees(o.heading) == pytest.approx(90, abs=.3)      # left is positive


def test_encoder_rollover_reset_and_lost_packets():
    o = Odometry()
    o.update(enc(32700, 32700))
    o.update(enc(-32736, -32736))
    assert o.x == pytest.approx(100 * MM_PER_COUNT / 1000)
    before = o.pose
    o.update(enc(0, 9000))           # counter reset, not a 4 m jump
    assert o.pose == before


def test_falls_back_to_distance_and_angle():
    o = Odometry()
    o.update({"distanceMm": 100, "angleDeg": 90})
    assert math.degrees(o.heading) == pytest.approx(90)
    assert o.source == "distance/angle"


def test_permanently_triggered_sensors_are_ignored_only_after_moving():
    c = Contacts()
    s = {"cliffLeft": True, "bumpsAndWheelDrops": {"bumpLeft": True}}
    c.update(s, 0)
    c.update(s, .1)
    assert c.cliff and c.bump == "front-left"
    c.update(s, .4)
    assert not c.cliff and not c.bump and c.stuck == {"cliffLeft", "bumpLeft"}
    c.update({}, .5)                 # it can change after all, so trust it again
    c.update(s, .5)
    assert c.cliff


def test_words():
    assert [direction(b) for b in (0, 90, 180, -90, 45)] == ["ahead", "left", "behind", "right", "ahead-left"]
    assert angle_words(62) == "60 degrees to your left"
    assert angle_words(-118) == "120 degrees to your right"
    assert angle_words(5) == "straight ahead"


def test_place_reports_relative_to_where_the_rover_faces_now():
    p = Place()
    p.landmark("Red Ball", 2, 0)
    assert "red ball is straight ahead, about 2 m" in " ".join(p.describe((0, 0, 0)))
    assert "red ball is 90 degrees to your right" in " ".join(p.describe((0, 0, math.pi / 2)))
    p.bump((0, 0, 0), "front")
    assert "behind 0.2 m" in " ".join(p.describe((0, 0, math.pi)))


def test_line_back_into_a_fresh_bump_is_recognised():
    p = Place()
    p.bump((0, 0, 0), "front")                         # something at x = 0.2
    now = p.bumps[0][3]
    assert p.in_the_way((-.5, 0), (1, 0), now)
    assert not p.in_the_way((-.5, 0), (.5, 1.2), now)  # well to the side
    assert not p.in_the_way((0, 0), (-1, 0), now)      # driving away from it
    assert not p.in_the_way((-.5, 0), (1, 0), now + 100)


def test_colours_get_plain_names():
    assert [colour_name(c) for c in ("#FFF94F", "#E303FC", "#12FA0A", "#8AFF97", "#101010", "", None, "teal")] == [
        "yellow", "purple", "green", "pale green", "black", "", "", ""]


def test_a_new_sighting_replaces_the_old_one():
    p = Place()
    p.see_things([("bag", [(1, 0)], 0), ("box", [(3, 0)], 0)])
    p.see_things([("blue bag", [(1.3, .2)], 1)])
    assert [t[0] for t in p.things] == ["box", "blue bag"]


def test_recall_tells_only_what_is_outside_the_picture():
    p = Place()
    for _ in range(2):
        p.see_things([("Couch", [(0, 2)], 0), ("Door", [(3, 0)], 0)])
    p.see_things([("Ghost", [(-2, 0)], 0)])
    assert {(round(b), w) for b, _, w in p.recall((0, 0, 0), 65)} == {(90, "couch"), (180, "ghost")}      # the door is in view
    assert {(round(b), w) for b, _, w in p.recall((0, 0, math.pi / 2), 65)} == {(-90, "door"), (90, "ghost")}


def test_a_thing_is_the_same_thing_under_another_name():
    p = Place()
    for n, spot in (("blue bag", (1.5, 0)), ("blue cushion", (1.7, .2)), ("blue bean bag", (1.6, -.1)), ("blue bag", (1.5, .1))):
        p.see_things([(n, [spot], 0)], (0, 0, 0))
    p.see_things([("cardboard box", [(1.6, 1.4)], 0), ("cardboard box", [(1.6, 2)], 0)], (0, 0, 0))
    assert len(p.memory) == 3 and p.memory[0].name == "blue bag" and p.memory[0].times == 4
    assert "blue bag" in [w for *_, w in p.recall((0, 0, math.pi), 65)]


def test_what_is_gone_is_forgotten_after_a_few_looks():
    p = Place()
    p.see_things([("ball", [(1, 0)], 0)], (0, 0, 0))
    for i in range(3):
        assert any(k.name == "ball" for k in p.memory)
        p.see_things([("wall", [(3, 0)], 0)], (0, 0, 0))                     # looks right past where it was
    assert not any(k.name == "ball" for k in p.memory)


def test_a_dark_object_is_only_told_once_it_has_a_name():
    p = Place()
    p.see_things([("dark object", [(-1, 0)], 0)], (0, 0, 0))
    p.see_things([("dark object", [(-1, 0)], 0)], (0, 0, 0))
    assert p.recall((0, 0, 0), 65) == []
    p.see_things([("black office chair", [(-1.1, 0)], 0)], (0, 0, 0))
    assert [w for *_, w in p.recall((0, 0, 0), 65)] == ["black office chair"]


def test_the_map_names_what_it_remembers():
    p = Place()
    p.see_things([("red couch", [(2, 0)], 0), ("object", [(1, 1)], 0)])
    assert p.known() == [("red couch", 2, 0, 0, None)]


def test_the_touchless_bumper_tells_near_from_open_floor():
    n = Near()
    assert n.update({"lightBumpLeftSignal": 40, "lightBumpCenterLeftSignal": 900, "lightBumpRightSignal": 20}) == {}      # high from the start: its own
    assert n.update({"lightBumpLeftSignal": 200, "lightBumpCenterLeftSignal": 900, "lightBumpRightSignal": 1500}) == {"left": 200, "right": 1500}
    assert Near.words(n.now) == "left (close), right (almost touching)"
    n.update({"lightBumpLeftSignal": 40})
    assert n.now == {} and n.closest["left"] == 200


def test_the_floor_map_keeps_what_was_driven_and_felt():
    f = Floor()
    for i in range(20):
        f.drive((i * .1, 0, 0))
    f.feel((1.9, 0, 0), "front")
    f.settle()
    assert f.cell(1, .1) in f.free and f.cell(1, .5) not in f.free and f.cell(2.09, 0) in f.felt
    free, felt = f.around((1.9, 0, 0))
    assert "behind" in free and "ahead" not in free and felt["ahead"][1] == "hit"
    for i in range(20, 25):
        f.drive((i * .1, 0, 0))                                 # it is gone: it drove right through
    f.settle()
    assert not f.felt


def test_floor_driven_while_slipping_is_not_on_the_map():
    f = Floor()
    f.drive((1, 0, 0))
    f.settle((1, 0, 0), (1, 0, 1.5))
    assert not f.free
    f.drive((0, 0, 0))
    f.drive((1, 0, 0))
    f.settle((1, 0, 0), (1, .2, 0))
    assert f.cell(1, .2) in f.free and f.cell(1, -.1) not in f.free


def test_a_photo_beats_name_and_distance():
    p = Place()
    known, = p.see_things([("blue bag", [(3, 0)], 0)])
    known.find = 7
    assert p.see_things([("beanbag chair", [(2.2, .8)], 0)], finds=[7]) == [known] and len(p.memory) == 1
    p.see_things([("beanbag chair", [(-6, 0)], 0)], finds=[7])
    assert len(p.memory) == 2                                   # that far away it is another one
