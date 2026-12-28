"""Recognises places by camera, to take out the drift of the wheels.

Wheels slip on carpet and in every bump, so after some minutes the rover thinks
it is somewhere else than it is. When a picture shows a spot it has pictured
before, the two together tell how far it is turned and which way it is from there.
Only pictures from one rover's one stay are compared: every rover may have
another camera, and each has its own lens, height, tilt and bars in the picture.
"""
import io
import math

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
WIDTH = 640
VOTES = 25              # points that must agree before two pictures count as one place
DEPTH = 6.5             # metres to what usually stands out, to guess how far it moved from how much that shifts
WHEELS = 60             # points it takes to overrule the wheels
SLIP = 3                # and how much sooner after a turn, per radian: that is when they slip
KEEP = 120


def features(jpeg, body=None):
    """What stands out in a picture: (points 0..1, descriptors, aspect). Leaves out the rover's own bars."""
    with Image.open(io.BytesIO(jpeg)) as im:
        aspect = im.width / im.height
        gray = np.asarray(im.convert("L").resize((WIDTH, round(WIDTH / aspect)), Image.BILINEAR))
    h, w = gray.shape
    mask = np.full_like(gray, 255)
    mask[int(h * .9):] = 0
    for line, side in zip(body or (), (0, 1)):
        if line:
            rows = np.interp(np.linspace(0, 1, h), np.linspace(0, 1, len(line)), line) + .02
            x = np.arange(w) / w
            mask[(x if side == 0 else 1 - x)[None] < rows[:, None]] = 0
    found, words = cv2.ORB_create(1500, fastThreshold=7).detectAndCompute(cv2.createCLAHE(3).apply(gray), mask)
    if words is None or len(found) < 60:
        return None
    points = np.array([k.pt for k in found]) / (w, h)
    return points, words, aspect


def _rays(view, lens):
    points, _, aspect = view
    r = np.stack(lens.rays(points[:, 0], points[:, 1], aspect), 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def _agree(old, new, lens):
    """What two pictures have in common: (pairs, their rays in each, how far each shifted, those level, those that agree with the most others)."""
    pairs = [p for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(old[1], new[1], k=2) if len(p) == 2]
    pairs = [m for m, n in pairs if m.distance < .75 * n.distance]
    if len(pairs) < 15:
        return None
    a, b = _rays(old, lens)[[m.queryIdx for m in pairs]], _rays(new, lens)[[m.trainIdx for m in pairs]]
    # Most of what stands out is far away, and shifts by just the turn. A turn and a
    # step sideways look nearly the same, so the turn has to come from those alone.
    shift = np.arctan2(b[:, 0], b[:, 2]) - np.arctan2(a[:, 0], a[:, 2])
    level = np.abs(np.arcsin(a[:, 1]) - np.arcsin(b[:, 1])) < math.radians(12)      # it only turns and rolls on a floor
    near = np.abs(shift[:, None] - shift[None]) < math.radians(2.5)
    votes = (near & level).sum(1) * level
    best = int(votes.argmax())
    return (pairs, a, b, shift, level, near[best] & level) if votes[best] >= 12 else None


def common(old, new, lens, most=80):
    """The points two pictures of one place agree on, for showing: [(x, y in the old one, x, y in the new one)], all 0..1."""
    found = _agree(old, new, lens)
    if not found:
        return []
    pairs = [m for m, ok in zip(found[0], found[5]) if ok]
    pairs = sorted(pairs, key=lambda m: m.distance)[:most]
    return [tuple(round(float(v), 3) for v in (*old[0][m.queryIdx], *new[0][m.trainIdx])) for m in pairs]


def compare(old, new, lens):
    """From one picture to another: (how many points agree, yaw, way, apart) or None.

    yaw: how far the rover is turned since, way: the direction it is in, both
    radians, left positive, seen from the old picture. apart: how far things
    shifted besides the turn, radians; with little of that, way means nothing.
    """
    same = _agree(old, new, lens)
    if not same:
        return None
    _, a, b, shift, level, those = same
    yaw = float(np.median(shift[those]))
    s, c = math.sin(yaw), math.cos(yaw)
    r = np.stack([b[:, 0] * c - b[:, 2] * s, b[:, 1], b[:, 2] * c + b[:, 0] * s], 1)        # as if it had not turned
    gap = np.linalg.norm(a - r, axis=1)
    keep = level & (gap < .6)
    a, r, gap = a[keep], r[keep], gap[keep]
    # What did move, moved away from the direction it went.
    ways = np.radians(np.arange(-180, 180, 4.))
    t = np.stack([-np.sin(ways), 0 * ways, np.cos(ways)], 1)
    flow = a - r                                             # toward way for things it came closer to
    toward = t[:, None] - a[None] * (t @ a.T)[..., None]
    toward /= np.maximum(np.linalg.norm(toward, axis=-1, keepdims=True), .1)
    agree = (toward * flow).sum(-1) - 1.5 * np.linalg.norm(flow - toward * (toward * flow).sum(-1, keepdims=True), axis=-1)
    way = float(ways[int(np.clip(agree, -.1, .1).sum(1).argmax())])
    return int(those.sum()), yaw, way, float(np.percentile(gap, 75))


class Views:
    """The pictures of one stay, each with where the rover was, and how sure that is."""

    def __init__(self, ahead=.15):
        self.ahead = ahead                                   # the camera sits this far before the middle of the rover
        self.clear()

    def clear(self):
        self.jpeg = None
        self.kept, self.last = [], None                      # (view, camera x, y, heading, sd of heading, sd of place, note)

    def find(self, view, lens):
        """The kept pictures that show the same place: [(kept, votes, yaw, way, apart)]. Takes a while."""
        found = [(k, m) for k in list(self.kept) if (m := compare(k[0], view, lens))]
        return [(k, *m) for k, m in found if m[0] >= VOTES]

    def settle(self, view, pose, found, note=None):
        """Where the rover really is, given where the wheels say it is and what find() found. Keeps the picture, with the note."""
        x, y, h = pose
        cx, cy = x + self.ahead * math.cos(h), y + self.ahead * math.sin(h)
        sh, sp, turn = 0., 0., 0.
        if self.last:
            (lx, ly, lh), sh, sp = self.last
            step, turn = math.dist((lx, ly), pose[:2]), abs(h - lh)
            sh += math.radians(1) + .04 * turn + .03 * step
            sp += .02 + .05 * step + step * sh
        # Heading: what most points say. The wheels have a vote too, as they are only now and then wrong, and then by a lot.
        if found:
            says = [(h, sh, WHEELS / (1 + SLIP * turn))] + [(k[3] + yaw, k[4] + math.radians(2.5) + .25 * apart, min(votes, 200)) for k, votes, yaw, _, apart in found]
            groups = [[i for i, b in enumerate(says) if abs(math.remainder(a[0] - b[0], 2 * math.pi)) < math.radians(8) + (sh if 0 in (i, n) else 0)]
                      for n, a in enumerate(says)]
            group = max(groups, key=lambda g: sum(says[i][2] for i in g))
            slipped, group = 0 not in group, [i for i in group if i]
            if group:
                weights = [says[i][2] / says[i][1] ** 2 for i in group]
                off = sum(w * math.remainder(says[i][0] - says[group[0]][0], 2 * math.pi) for w, i in zip(weights, group)) / sum(weights)
                off, sd = math.remainder(says[group[0]][0] + off - h, 2 * math.pi), min(says[i][1] for i in group)
                if slipped and self.last:
                    sp += math.dist(self.last[0][:2], pose[:2]) * min(1, abs(off))
                if slipped or sd < sh:              # averaging the two was worse: 5 degrees off instead of 1.4 in real drives
                    h, sh = h + off, sd
                    cx, cy = x + self.ahead * math.cos(h), y + self.ahead * math.sin(h)
                group = [i - 1 for i in group]
                # Place: from each picture a direction, and roughly a distance.
                info, aim = np.eye(2) / max(sp, .02) ** 2, np.array([cx, cy]) / max(sp, .02) ** 2
                for i in sorted(group, key=lambda i: found[i][0][5])[:6]:
                    k, _, _, way, apart = found[i]
                    far, to = apart * DEPTH, k[3] + way
                    u = np.array([math.cos(to), math.sin(to)])
                    along, aside = (1 / (s + .06 + k[5]) ** 2 for s in (.6 * far, .3 * far))
                    m = (np.outer(u, u) * along + (np.eye(2) - np.outer(u, u)) * aside) / min(len(group), 6) * 1.5
                    info, aim = info + m, aim + m @ (np.array(k[1:3]) + far * u)
                cx, cy = np.linalg.solve(info, aim)
                sp = float(np.sqrt(np.linalg.inv(info)[0, 0]))
        x, y = float(cx - self.ahead * math.cos(h)), float(cy - self.ahead * math.sin(h))
        self.last = (x, y, h), sh, sp
        if not any(apart < .03 and abs(yaw) < math.radians(6) for _, _, yaw, _, apart in found):       # else it has this view
            self.kept.append((view, float(cx), float(cy), h, sh, sp, note))
            if len(self.kept) > KEEP:
                del self.kept[max(range(len(self.kept) - 10), key=lambda i: self.kept[i][4] + self.kept[i][5])]
        return x, y, h
