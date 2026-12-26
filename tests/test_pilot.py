import asyncio
import math

import pytest

from slopdriver.pilot import Move, Pilot
from slopdriver.world import Contacts, Odometry, Place


class Rig:
    """A perfect two-wheeled robot, with an optional wall at x = wall."""

    def __init__(self, wall=None, stuck=False):
        self.odo, self.contacts, self.place = Odometry(.235), Contacts(), Place()
        self.sent, self.block, self.wall, self.stuck = [], "", wall, stuck
        self.pilot = Pilot(self.odo, self.contacts, self.place, self.send, lambda: self.block)
        self.pilot.TICK = .001

    async def send(self, left, right):
        self.sent.append((left, right))

    async def run(self, move, ticks=2000, dt=.05):
        self.pilot.start(move)
        for _ in range(ticks):
            self.pilot._sent = 0
            await self.pilot.tick()
            if not self.pilot.moving:
                break
            left, right = self.pilot.wheels
            if not self.stuck:
                self.odo.move((left + right) / 2000 * dt, (right - left) / 235 * dt)
            hit = self.wall is not None and self.odo.x + .17 > self.wall
            self.contacts.update({"bumpsAndWheelDrops": {"bumpLeft": hit, "bumpRight": hit}}, self.odo.travelled)
        return move


@pytest.mark.parametrize("target", [(1.5, 0), (1, 1), (-1, .5), (.5, -1.2)])
def test_go_reaches_the_exact_spot(target):
    r = Rig()
    m = asyncio.run(r.run(Move("go", target=target)))
    assert m.ok and math.dist(r.odo.pose[:2], target) < .08
    assert r.sent[-1] == (0, 0)


@pytest.mark.parametrize("deg", [90, -45, 180, -170])
def test_turn_is_accurate_and_signed(deg):
    r = Rig()
    m = asyncio.run(r.run(Move("turn", heading=math.radians(deg))))
    assert m.ok and math.degrees(r.odo.heading) == pytest.approx(deg, abs=4)


def test_bump_stops_and_does_nothing_else():
    r = Rig(wall=.6)
    m = asyncio.run(r.run(Move("go", target=(2, 0))))
    assert not m.ok and "bumped" in m.result and len(r.place.bumps) == 1
    assert r.sent[-1] == (0, 0) and min(min(p) for p in r.sent) >= 0      # it never reversed by itself
    back = asyncio.run(r.run(Move("back", distance=.3)))
    assert back.ok


def test_blocked_reason_stops_the_wheels():
    r = Rig()
    r.block = "not your turn to drive"
    m = asyncio.run(r.run(Move("go", target=(1, 0))))
    assert "not your turn" in m.result and not any(any(p) for p in r.sent)


def test_wheels_turning_without_movement_is_reported(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("slopdriver.pilot.time.monotonic", lambda: clock.__setitem__(0, clock[0] + .02) or clock[0])
    r = Rig(stuck=True)
    m = asyncio.run(r.run(Move("go", target=(1, 0))))
    assert "stuck" in m.result and r.sent[-1] == (0, 0)


def test_no_model_decision_means_no_motion():
    r = Rig()

    async def idle():
        for _ in range(50):
            await r.pilot.tick()
    asyncio.run(idle())
    assert r.sent == []


def test_push_carries_on_after_touching_and_only_then():
    rig = Rig(wall=.6)
    move = asyncio.run(rig.run(Move("go", target=(1.5, 0), push=.2)))
    assert move.ok and move.touched is not None and not rig.place.bumps
    assert rig.odo.travelled - move.touched == pytest.approx(.2, abs=.03)
