"""What the rover has measured: where it is, where it has been, what it hit.

Everything here is bookkeeping handed to the model as facts. Nothing in this
file chooses where to go. Metres and radians; x forward, y left at the start.
"""
import colorsys
import math
import time
import re
from collections import Counter, deque

MM_PER_COUNT = math.pi * 72 / 508.8
CLIFFS = ("cliffLeft", "cliffFrontLeft", "cliffFrontRight", "cliffRight")
LIGHTS = (("left", "lightBumpLeftSignal"), ("front-left", "lightBumpFrontLeftSignal"),
          ("front", "lightBumpCenterLeftSignal"), ("front", "lightBumpCenterRightSignal"),
          ("front-right", "lightBumpFrontRightSignal"), ("right", "lightBumpRightSignal"))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def direction(bearing):
    """Words for a bearing in degrees, left positive."""
    names = ("ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right", "ahead-right")
    return names[round((bearing % 360) / 45) % 8]


def colour_name(code):
    """A plain word for a colour like #E303FC, or ""."""
    try:
        r, g, b = (int(str(code).lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return ""
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if val < .2:
        return "black"
    if sat < .15:
        return "white" if val > .8 else "grey"
    names = ((15, "red"), (42, "orange"), (68, "yellow"), (165, "green"), (195, "turquoise"), (255, "blue"), (315, "purple"), (345, "pink"), (361, "red"))
    name = next(n for limit, n in names if hue * 360 < limit)
    return ("dark " if val < .5 else "pale " if sat < .55 else "") + name


def angle_words(bearing):
    """A bearing the model can feed straight back into turn_left / turn_right."""
    b = math.remainder(bearing, 360)
    if abs(b) < 12:
        return "straight ahead"
    if abs(b) > 165:
        return "directly behind you"
    return f"{abs(round(b / 5) * 5)} degrees to your {'left' if b > 0 else 'right'}"


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


class Odometry:
    """Wheel encoders first: they are cumulative, so lost packets don't lose distance."""

    def __init__(self, wheel_base=0.235):
        self.wheel_base = wheel_base
        self.reset()

    def reset(self):
        self.x = self.y = self.heading = 0.0
        self.travelled = 0.0      # total path length, metres
        self.source = "none"
        self.moved_at = 0         # when the wheels last turned
        self._enc = None
        self.history = deque(maxlen=200)

    @property
    def pose(self):
        return self.x, self.y, self.heading

    def move(self, dist, turn):
        mid = self.heading + turn / 2
        self.x += dist * math.cos(mid)
        self.y += dist * math.sin(mid)
        self.heading += turn      # unwrapped on purpose, so turns can be measured
        self.travelled += abs(dist)
        if abs(dist) > .001 or abs(turn) > .003:
            self.moved_at = time.monotonic()
        self.history.append((time.monotonic(), self.pose))

    def update(self, s):
        el, er = s.get("encoderCountsLeft"), s.get("encoderCountsRight")
        if _num(el) and _num(er):
            last, self._enc = self._enc, (el, er)
            self.source = "encoders"
            if last is None:
                self.history.append((time.monotonic(), self.pose))
                return
            dl, dr = (((n - o + 32768) % 65536 - 32768) * MM_PER_COUNT / 1000 for n, o in zip(self._enc, last))
            if max(abs(dl), abs(dr)) < .6:      # bigger means the counter was reset
                self.move((dl + dr) / 2, (dr - dl) / self.wheel_base)
        elif _num(s.get("distanceMm")) and _num(s.get("angleDeg")):
            self.source = "distance/angle"
            if abs(s["distanceMm"]) < 600 and abs(s["angleDeg"]) < 180:
                self.move(s["distanceMm"] / 1000, math.radians(s["angleDeg"]))

    def correct(self, pose):
        """The wheels turned but it did not get anywhere: it is still here."""
        self.x, self.y, self.heading = pose
        self.history.append((time.monotonic(), self.pose))

    def shift(self, was, now):
        """It turns out to be at another spot than the wheels said: was -> now. Keeps what it moved since."""
        turn = now[2] - was[2]
        s, c = math.sin(turn), math.cos(turn)

        def there(p):
            dx, dy = p[0] - was[0], p[1] - was[1]
            return now[0] + dx * c - dy * s, now[1] + dx * s + dy * c, p[2] + turn
        self.x, self.y, self.heading = there(self.pose)
        self.history = deque(((t, there(p)) for t, p in self.history), maxlen=self.history.maxlen)

    def at(self, stamp):
        """Pose when a camera frame was taken."""
        for t, pose in reversed(self.history):
            if t <= stamp:
                return pose
        return self.history[0][1] if self.history else self.pose


class Contacts:
    """Bumper, cliff and wheel-drop state, with broken sensors filtered out.

    Some rovers report a cliff or bumper permanently. A flag which stays on
    while the rover travels a fair distance cannot be real, so it is ignored
    until it turns off again.
    """
    STUCK = 0.25

    def __init__(self):
        self.since = {}
        self.stuck = set()
        self.active = set()
        self.pushing = False      # shoving something: a bumper that stays pressed is normal then

    def update(self, sensors, travelled):
        b = sensors.get("bumpsAndWheelDrops") or {}
        flags = {k for k in ("bumpLeft", "bumpRight", "wheelDropLeft", "wheelDropRight") if b.get(k) is True}
        flags |= {k for k in CLIFFS if sensors.get(k) is True}
        for k in list(self.since):
            if k not in flags:
                del self.since[k]
                self.stuck.discard(k)
        if self.pushing:
            self.since = {k: v for k, v in self.since.items() if not k.startswith("bump")}
        for k in flags:
            if travelled - self.since.setdefault(k, travelled) > self.STUCK:
                self.stuck.add(k)
        self.active = flags - self.stuck

    @property
    def bump(self):
        l, r = "bumpLeft" in self.active, "bumpRight" in self.active
        return "front" if l and r else "front-left" if l else "front-right" if r else ""

    @property
    def cliff(self):
        return bool(self.active & set(CLIFFS))

    @property
    def wheel_drop(self):
        return bool(self.active & {"wheelDropLeft", "wheelDropRight"})


class Near:
    """The touchless bumper: light sensors that notice things a few centimetres away.

    Over open floor they read 10 to 55, in the half second before a bump mostly
    350 and up. Something of its own in front of one reads high all the time,
    so each is held against the lowest it ever read.
    """
    ANGLES = {"left": 65, "front-left": 38, "front": 0, "front-right": -38, "right": -65}

    def __init__(self):
        self.floor, self.now, self.closest = {}, {}, {}

    def update(self, sensors):
        self.now = {}
        for side, key in LIGHTS:
            v = sensors.get(key)
            if _num(v):
                self.floor[key] = low = min(v, self.floor.get(key, v))
                if v > max(120, 3 * low):
                    self.now[side] = max(v, self.now.get(side, 0))
        for side, v in self.now.items():
            self.closest[side] = max(v, self.closest.get(side, 0))      # since someone cleared it
        return self.now

    @staticmethod
    def words(sides):
        return ", ".join(f"{k} ({'almost touching' if v > 1200 else 'very close' if v > 400 else 'close'})" for k, v in sides.items())


class Floor:
    """Which floor is free, because it drove there, and where something stood in the way, felt or sensed. In squares of 10 cm.

    What it did since the last picture waits until the camera has had its say
    about where that was. Things felt fade, as robots and toys move on.
    """
    CELL, FADE = .1, 900

    def __init__(self):
        self.clear()

    def clear(self):
        self.free, self.felt, self.waiting = {}, {}, []

    def drive(self, pose):
        if not self.waiting or math.dist(self.waiting[-1][1][:2], pose[:2]) > .05 or self.waiting[-1][0] != "free":
            self.waiting.append(("free", pose))

    def feel(self, pose, side, gap=0, kind="hit"):
        a = pose[2] + math.radians(Near.ANGLES.get(side, 0))
        spot = pose[0] + (.19 + gap) * math.cos(a), pose[1] + (.19 + gap) * math.sin(a)
        if not self.waiting or self.waiting[-1][0] != kind or math.dist(self.waiting[-1][1], spot) > .05:
            self.waiting.append((kind, spot))

    def settle(self, was=(0, 0, 0), now=(0, 0, 0)):
        """The camera says it is at now, not at was. The error crept in along the way."""
        turn, waiting, self.waiting = now[2] - was[2], self.waiting, []
        if abs(turn) > math.radians(20) or math.dist(was[:2], now[:2]) > .4:
            return                                      # it slipped somewhere: no telling where all this was
        s, c, t = math.sin(turn), math.cos(turn), time.monotonic()
        for i, (kind, p) in enumerate(waiting, 1):
            dx, dy, part = p[0] - was[0], p[1] - was[1], i / len(waiting)
            x = p[0] + part * (now[0] + dx * c - dy * s - p[0])
            y = p[1] + part * (now[1] + dx * s + dy * c - p[1])
            if kind != "free":
                self.felt[self.cell(x, y)] = t, kind
                continue
            for i in range(-2, 3):
                for j in range(-2, 3):
                    if i * i + j * j < 3.5:             # as wide as the rover
                        self.free[self.cell(x + i * self.CELL, y + j * self.CELL)] = t
                        if i * i + j * j < 1.5:
                            self.felt.pop(self.cell(x + i * self.CELL, y + j * self.CELL), None)
        self.felt = {k: v for k, v in self.felt.items() if t - v[0] < self.FADE}

    def cell(self, x, y):
        return math.floor(x / self.CELL), math.floor(y / self.CELL)

    def middle(self, cell):
        return (cell[0] + .5) * self.CELL, (cell[1] + .5) * self.CELL

    def around(self, pose):
        """({direction: squares it drove over within 2.5 m}, {direction: (metres, kind)} of the nearest thing felt within 1.5 m)."""
        free, felt = {}, {}
        for cell in self.free:
            b, d = Place.relative(pose, *self.middle(cell))
            if .35 < d < 2.5:
                free[direction(b)] = free.get(direction(b), 0) + 1
        for cell, (_, kind) in self.felt.items():
            b, d = Place.relative(pose, *self.middle(cell))
            if d < 1.5 and (direction(b) not in felt or d < felt[direction(b)][0]):
                felt[direction(b)] = d, kind
        return free, felt


VAGUE = re.compile(r"\b(objects?|things?|items?|shapes?|structures?|something)\W*$")       # "dark object" is nothing to go back to


class Known:
    """A thing it has seen, which stays where it is when it looks away.

    The same bean bag is a blue bag, a blue cushion and a beanbag chair in three
    pictures in a row, so where it stands decides what is the same thing, and
    words only help. Distances judged from one picture are rough, more so from afar.
    """

    def __init__(self, name, spot, away, now):
        self.names, self.spot, self.away = Counter(), spot, away
        self.find, self.label = None, ""        # its number and name in the index of finds
        self.missed = 0           # times it should have been in the picture and was not
        self.saw(name, spot, away, now)

    @property
    def name(self):
        """What it was called most, by a real name if it ever had one."""
        if self.label and not VAGUE.search(self.label):
            return self.label
        return max(self.names, key=lambda n: (not VAGUE.search(n), self.names[n]))

    @property
    def times(self):
        return sum(self.names.values())

    def saw(self, name, spot, away, now):
        self.names[name] += 1
        new = max(.3, self.away ** 2 / (self.away ** 2 + away ** 2))       # the closer look counts for more
        self.spot = tuple(o + new * (n - o) for o, n in zip(self.spot, spot))
        self.away = min(self.away * 1.1, away) if away < self.away else self.away * 1.1
        self.seen, self.missed = now, 0

    def like(self, name, spot, away):
        """How well a sighting fits, 0 = perfect, None = something else."""
        mine, its = (set(re.findall(r"[a-z]+", n)) - {"a", "the", "of", "with", "large", "small", "big", "object", "thing"} for n in (" ".join(self.names), name))
        kind = re.findall(r"[a-z]+", name)[-1:] and re.findall(r"[a-z]+", name)[-1] in mine
        near = (.5 + .35 * max(away, min(self.away, 3)) if kind else .4 + .2 * away if mine & its else .35)
        gap = math.dist(self.spot, spot)
        return gap / near if gap < near else None


class Place:
    """Trail, bumps and named things, kept in the odometry frame."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.trail = []
        self.bumps = deque(maxlen=12)
        self.landmarks = {}
        self.looks = deque(maxlen=40)       # poses pictures were judged from
        self.things = deque(maxlen=24)      # (name, floor points, time): what it boxed lately
        self.floor = Floor()
        self.memory = []                    # Known things, kept for as long as it knows where it is itself

    def looked(self, pose):
        self.looks.append(pose)

    def step(self, pose):
        if not self.trail or math.dist(self.trail[-1], pose[:2]) > .12:
            self.trail = (self.trail + [(round(pose[0], 2), round(pose[1], 2))])[-1500:]

    def untrail(self, pose, points):
        """Take back the part of the trail that was only spinning wheels."""
        self.trail = self.trail[:points]
        self.step(pose)

    def bump(self, pose, side, kind="bumped"):
        a = pose[2] + {"front-left": .6, "front-right": -.6}.get(side, 0)
        self.floor.feel(pose, side)
        self.bumps.append((pose[0] + .2 * math.cos(a), pose[1] + .2 * math.sin(a), kind, time.monotonic()))

    def see_things(self, fresh, pose=(0, 0, 0), finds=()):
        """Add newly boxed things, seen from pose. A new sighting replaces older ones of the same thing.

        finds: for each its number in the index, None if its photo is new. Returns the Known for each.
        """
        def middle(points):
            return points[len(points) // 2]
        found, now = [], time.monotonic()
        for n, (name, points, _) in enumerate(fresh):
            find = finds[n] if n < len(finds) else None
            spot, name = middle(points), name.strip().lower()
            away = math.dist(spot, pose[:2])
            fits = [(fit, i) for i, k in enumerate(self.memory) if k not in found and (fit := k.like(name, spot, away)) is not None]
            # The same by its photo, and about there: that beats the name, and distances judged from afar are rough.
            fits += [(math.dist(k.spot, spot) / 9, i) for i, k in enumerate(self.memory)
                     if find and k.find == find and k not in found and math.dist(k.spot, spot) < 1 + .4 * max(away, k.away)]
            if fits:
                found.append(self.memory[min(fits)[1]])
                found[-1].saw(name, spot, away, now)
            else:
                self.memory.append(Known(name, spot, away, now))
                found.append(self.memory[-1])
        if found:
            # It names the nearest things. What stands closer than those, right in view, and is not named is gone.
            reach = max(math.dist(k.spot, pose[:2]) for k in found)
            for k in self.memory:
                b, d = self.relative(pose, *k.spot)
                if k not in found and abs(b) < 35 and .5 < d < reach - .7:
                    k.missed += 1
        self.memory = [k for k in self.memory if k.missed < 3]
        if len(self.memory) > 60:
            self.memory.remove(min(self.memory, key=lambda k: (k.times > 1, k.seen)))
        kept = [t for t in self.things if not any(math.dist(middle(t[1]), middle(f[1])) < .6 for f in fresh)]
        self.things.clear()
        self.things.extend(kept + fresh)
        return found

    def first_on_the_way(self, start, angle, reach, skip=None, now=None, memory=12, half=.2, around=.3):
        """The first thing boxed in the last seconds that a straight drive would hit: (metres to it, name), or None.

        Reaches back a little, because the thing it is about to clip has often
        just left the picture. skip is a spot it wants to touch, and things within `around` of it don't count.
        """
        now, first = time.monotonic() if now is None else now, None
        c, s = math.cos(angle), math.sin(angle)
        for name, points, t in self.things:
            if now - t > memory or skip and any(math.dist(p, skip) < around for p in points):
                continue
            for x, y in points:
                dx, dy = x - start[0], y - start[1]
                along = dx * c + dy * s
                if 0 < along < reach + half and abs(dy * c - dx * s) < half and (first is None or along < first[0]):
                    first = along, name
        return first

    def recall(self, pose, half):
        """What it knows is around but outside the picture, whose edges are `half` degrees off centre: [(bearing, metres, what)].

        Only outside: told what it saw where it is looking now, it repeats that instead of looking.
        """
        now, near = time.monotonic(), {}
        for k in self.memory:
            b, d = self.relative(pose, *k.spot)
            # What it saw just now it knows. Seen only once and long ago may have been a mistake.
            if abs(b) > half and .3 < d < 8 and not VAGUE.search(k.name) and (k.times > 1 or now - k.seen < 120):
                rank = d + min(3, (now - k.seen) / 60)
                if k.name not in near or rank < near[k.name][0]:
                    near[k.name] = rank, b, d
        return [(b, d, name) for name, (_, b, d) in sorted(near.items(), key=lambda i: i[1])[:8]]

    def known(self):
        """The things worth a name on the map: [(name, x, y, seconds since it saw them, number in the index)]."""
        now = time.monotonic()
        return [(k.name, round(k.spot[0], 2), round(k.spot[1], 2), round(now - k.seen), k.find) for k in self.memory
                if not VAGUE.search(k.name) and (k.times > 1 or now - k.seen < 120)]

    def landmark(self, name, x, y):
        name = name.strip().lower()[:40]
        if name:
            self.landmarks.pop(name, None)
            self.landmarks[name] = (x, y, time.monotonic())
            while len(self.landmarks) > 14:
                self.landmarks.pop(next(iter(self.landmarks)))

    def in_the_way(self, start, target, now=None, memory=90):
        """Does this straight line run back into something it hit a moment ago?"""
        now = time.monotonic() if now is None else now
        (ax, ay), (bx, by) = start[:2], target
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        for x, y, _, t in self.bumps:
            if now - t > memory or not length:
                continue
            along = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / length))
            passes = math.hypot(ax + along * dx - x, ay + along * dy - y)
            # Driving away from the spot it is touching is fine.
            if passes < .15 and passes < math.hypot(x - ax, y - ay) - .04:
                return True
        return False

    @staticmethod
    def relative(pose, x, y):
        dx, dy = x - pose[0], y - pose[1]
        return math.degrees(wrap(math.atan2(dy, dx) - pose[2])), math.hypot(dx, dy)

    def describe(self, pose):
        lines = []
        seen, felt = self.floor.around(pose)
        order = ("ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right", "ahead-right")
        been = [k for k in order if seen.get(k, 0) >= 12]
        if been:
            fresh = [k for k in order if k not in seen]
            lines.append("Already driven through: " + ", ".join(been) + "." +
                         (" Not visited yet: " + ", ".join(fresh) + "." if fresh else ""))
        near = []
        for x, y, kind, _ in reversed(self.bumps):
            b, d = self.relative(pose, x, y)
            text = f"{direction(b)} {d:.1f} m"
            if d < 1.5 and text not in near:
                near.append(text)
        sensed = [f"{k} {d:.1f} m" for k, (d, kind) in sorted(felt.items(), key=lambda i: i[1]) if kind == "sensed"]
        if near:
            lines.append("Invisible-to-you obstacles you hit nearby: " + "; ".join(near[:4]) + ".")
        if sensed:
            lines.append("Your touchless bumper sensed something there when you passed: " + "; ".join(sensed[:4]) + ".")
        here = [math.degrees(p[2] - pose[2]) for p in self.looks if math.dist(p[:2], pose[:2]) < .5]
        if len(here) > 1:
            done = {direction(b) for b in here}
            missing = [k for k in ("ahead", "left", "behind", "right") if k not in done
                       and not any(abs(math.remainder(b - {"ahead": 0, "left": 90, "behind": 180, "right": 270}[k], 360)) < 40 for b in here)]
            lines.append("From this spot you have already looked: " + ", ".join(k for k in order if k in done) + "." +
                         (" Not looked yet: " + ", ".join(missing) + "." if missing else " That is every direction, so drive somewhere."))
        marks = []
        for name, (x, y, _) in reversed(self.landmarks.items()):
            b, d = self.relative(pose, x, y)
            if d < 8:
                marks.append(f"{name} is {angle_words(b)}, about {d:.0f} m" if d > .7 else f"{name} is right here")
        if marks:
            lines.append("Where things you noted are now: " + "; ".join(marks[:5]) + ".")
        return lines
