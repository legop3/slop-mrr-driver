"""Turn a pixel the model pointed at into a heading and distance on the floor.

Bearings are degrees, positive to the LEFT (same as rover heading).
Image coordinates are normalised 0..1 from the top left.
"""
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class Lens:
    hfov: float = 110.0      # horizontal field of view, degrees
    model: str = "pinhole"   # or "fisheye" (equidistant), for very wide lenses
    height: float = 0.10     # camera height above the floor, metres
    pitch: float = 0.0       # camera tilt, degrees, positive looks up

    def ray(self, x, y, aspect):
        """Unit-less direction (right, up, forward) seen at an image point."""
        u, v = 2 * x - 1, (2 * y - 1) / aspect
        half = math.radians(self.hfov / 2)
        if self.model == "fisheye":
            r = math.hypot(u, v)
            k = math.sin(r * half) / r if r > 1e-9 else half
            rx, ry, rz = u * k, v * k, math.cos(r * half)
        else:
            rx, ry, rz = u, v, 1 / math.tan(half)
        t = math.radians(self.pitch)
        return rx, rz * math.sin(t) - ry * math.cos(t), rz * math.cos(t) + ry * math.sin(t)

    def rays(self, x, y, aspect):
        """ray() for whole arrays of points."""
        u, v, half = 2 * x - 1, (2 * y - 1) / aspect, math.radians(self.hfov / 2)
        if self.model == "fisheye":
            r = np.maximum(np.hypot(u, v), 1e-9)
            k = np.sin(r * half) / r
            rx, ry, rz = u * k, v * k, np.cos(r * half)
        else:
            rx, ry, rz = u, v, np.full_like(u, 1 / math.tan(half))
        t = math.radians(self.pitch)
        return rx, rz * math.sin(t) - ry * math.cos(t), rz * math.cos(t) + ry * math.sin(t)

    def pixels(self, right, up, fwd, aspect):
        """The way back: image points (0..1) where these directions show up. Off the picture is outside 0..1."""
        t, half = math.radians(self.pitch), math.radians(self.hfov / 2)
        ry, rz = fwd * math.sin(t) - up * math.cos(t), fwd * math.cos(t) + up * math.sin(t)
        if self.model == "fisheye":
            flat = np.maximum(np.hypot(right, ry), 1e-9)
            k = np.arctan2(flat, rz) / half / flat
        else:
            k = np.where(rz > 1e-3, 1 / np.maximum(rz, 1e-3) / math.tan(half), 1e3)
        return (right * k + 1) / 2, (ry * k * aspect + 1) / 2

    def floor_point(self, x, y, aspect):
        """(bearing, distance) of the floor at an image point. Distance is inf at or above the horizon."""
        right, up, fwd = self.ray(x, y, aspect)
        flat = math.hypot(right, fwd)
        distance = self.height * flat / -up if up < -1e-6 else math.inf
        return math.degrees(math.atan2(-right, fwd)), distance


def footprint(lens, box, aspect):
    """Where a boxed thing (x1, y1, x2, y2, all 0..1) meets the floor: [(bearing, metres)] along its bottom edge."""
    x1, y1, x2, y2 = box
    points = [lens.floor_point(x1 + (x2 - x1) * i / 16, max(y1, y2), aspect) for i in range(17)]
    return [p for p in points if p[1] < 4]


def _gray(jpeg, width=160):
    with Image.open(io.BytesIO(jpeg)) as im:
        im = im.convert("L")
        return np.asarray(im.resize((width, round(width * im.height / im.width))), dtype=np.float32)


def lens_scores(before, after, turned, body=None):
    """Evidence about the lens from one turn of the rover on the spot.

    `turned` is the odometry heading change in degrees (left positive). Every
    candidate lens predicts how the picture should have shifted. Returns how well
    each one matches, {(hfov, model): -1..1}, or None when the pictures can't tell.
    """
    if not 8 <= abs(turned) <= 40:
        return None
    a, b = _gray(before), _gray(after)
    if a.shape != b.shape:
        return None
    h, w = b.shape
    # Between the rover's own bars only. They don't move when it turns, and a
    # bar in the measured part makes the lens look far wider than it is.
    left, right = (max(.2, max(line[:int(len(line) * .55)]) + .02) if line else .2 for line in body or (None, None))
    # Upper part only: nearby floor shifts from parallax, not just rotation.
    ys, xs = np.mgrid[int(h * .08):int(h * .52), int(w * left):int(w * (1 - right))]
    u, v = 2 * (xs + .5) / w - 1, (2 * (ys + .5) / h - 1) * h / w
    s, c = math.sin(math.radians(turned)), math.cos(math.radians(turned))
    target = b[ys, xs]
    scores = {}
    for model, fovs in (("pinhole", range(40, 131, 3)), ("fisheye", range(80, 191, 3))):
        for fov in fovs:
            half = math.radians(fov / 2)
            if model == "pinhole":
                f = 1 / math.tan(half)
                rx, ry, rz = u, v, np.full_like(u, f)
            else:
                r = np.maximum(np.hypot(u, v), 1e-9)
                k = np.sin(r * half) / r
                rx, ry, rz = u * k, v * k, np.cos(r * half)
            # Rotate the new view's rays back into the old camera frame.
            ox, oz = rx * c - rz * s, rz * c + rx * s
            if model == "pinhole":
                ok = oz > 1e-3
                z = np.where(ok, oz, 1)
                pu, pv = ox / z * f, ry / z * f
            else:
                flat = np.maximum(np.hypot(ox, ry), 1e-9)
                theta = np.arctan2(flat, oz) / half
                ok = np.ones_like(ox, bool)
                pu, pv = ox / flat * theta, ry / flat * theta
            px, py = (pu + 1) * w / 2 - .5, (pv * w / h + 1) * h / 2 - .5
            ok = ok & (px > w * (left - .03)) & (px < w * (1.03 - right)) & (py >= 0) & (py < h - 1)
            if ok.sum() < target.size * .25:
                continue
            p = a[py[ok].round().astype(int), px[ok].round().astype(int)]
            q = target[ok]
            p, q = p - p.mean(), q - q.mean()
            d = math.sqrt(float((p * p).sum() * (q * q).sum()))
            if d > 1:
                scores[fov, model] = float((p * q).sum()) / d
    if len(scores) < 5:
        return None
    best = max(scores.values())
    # A flat score curve means a blank wall: nothing was measured.
    if best < .7 or best - float(np.median(list(scores.values()))) < .12:
        return None
    return scores


def best_fit(turns):
    """The candidate that explains all measurements together best."""
    shared = set.intersection(*(set(t) for t in turns)) if turns else ()
    return max(shared, key=lambda k: sum(t[k] for t in turns), default=None)


def settled(turns, need=4, spread=8):
    """The lens (or camera height, or anything scored like it) once there is enough evidence, else None.

    Enough means that leaving out any single turn would not change the answer,
    so one bad measurement can't decide it.
    """
    best = best_fit(turns) if len(turns) >= need else None
    if not best:
        return None
    others = [best_fit(turns[:i] + turns[i + 1:]) for i in range(len(turns))]
    return best if all(o and o[1] == best[1] and abs(o[0] - best[0]) <= spread for o in others) else None


def _texture(jpeg, width=240):
    """Fine detail only: the rover's own lamp moves along with it and would vote for "no movement"."""
    with Image.open(io.BytesIO(jpeg)) as im:
        im = im.convert("L").resize((width, round(width * im.height / im.width)))
        return np.asarray(im, np.float32) - np.asarray(im.filter(ImageFilter.GaussianBlur(9)), np.float32)


def detail(jpeg):
    """The fine detail in the middle of a picture, away from its own bars, for comparing two pictures."""
    with Image.open(io.BytesIO(jpeg)) as im:
        im.draft("L", (320, 240))
        g = im.convert("L").resize((160, 120))
        d = np.asarray(g, float) - np.asarray(g.filter(ImageFilter.GaussianBlur(8)), float)
    return d[10:112, 40:120]


def likeness(a, b):
    """1 = the same view. In 1000 real drives and turns, 10 cm or 10 degrees brought it under .8 nearly every time; stuck it stays near 1."""
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def upright_edges(jpeg, size=(160, 120)):
    """How upright the edge at each spot of one picture is, 0..1, hardly minding contrast or which side is brighter."""
    with Image.open(io.BytesIO(jpeg)) as im:
        a = np.asarray(im.convert("L").resize(size).filter(ImageFilter.GaussianBlur(1)), float)
    gy, gx = np.gradient(a)
    return np.abs(gx) / (np.hypot(gx, gy) + 2)


def own_body(edges, steady=.63):
    """The outline of the bars or arms at the sides of the picture, from pictures taken all over the place.

    Colour and light on them change, plain floor looks the same everywhere, but
    only the rover's own body has its edges in the same place every time.
    Returns [left, right]: how far each reaches in, 0..1, from top to bottom; None for a side without any.
    """
    mean = sum(edges) / len(edges)            # real bars reach about .8, a place without any .45
    h, w = mean.shape
    rows, sides = np.arange(h), []
    for m in (mean, mean[:, ::-1]):
        m = m[:, 2:int(w * .35)]
        best, back = m[0], []
        for y in range(1, h):                       # the best unbroken line from top to bottom
            options = np.stack([np.pad(best, 2, constant_values=-9)[k:k + m.shape[1]] for k in range(5)])
            back.append(options.argmax(0) - 2)
            best = options.max(0) + m[y]
        path = [int(best.argmax())]
        for step in back[::-1]:
            path.append(path[-1] + int(step[path[-1]]))
        path = np.array(path[::-1])
        if np.median(m[rows, path]) < steady:
            sides.append(None)
            continue
        smooth = [np.median(path[max(0, y - 3):y + 4]) for y in rows]
        sides.append([round(float(x + 3) / w, 3) for x in smooth])
    return sides


def floor_scores(before, after, forward, turned, lens):
    """Evidence about how high the camera sits and how it is tilted, from one short straight drive.

    The nearer the camera is to the floor, the faster the floor streams past.
    forward is metres, turned degrees. Returns {(height in cm, tilt in degrees): -1..1},
    or None when the floor is too plain to tell.
    """
    a, b = _texture(before), _texture(after)
    if a.shape != b.shape:
        return None
    h, w = b.shape
    ys, xs = np.mgrid[int(h * .62):int(h * .97), int(w * .3):int(w * .7)]      # floor, clear of padded arms
    x, y = (xs + .5) / w, (ys + .5) / h
    target, scores = b[ys, xs], {}
    s, c = math.sin(math.radians(turned)), math.cos(math.radians(turned))
    for tilt in range(-8, 15, 2):
        view = Lens(lens.hfov, lens.model, 1, tilt)
        right, up, fwd = view.rays(x, y, w / h)
        down = np.maximum(-up, 1e-3)
        for cm in range(5, 31):
            k = cm / 100 / down                       # where these pixels meet the floor, seen from the new spot
            r, f = right * k, fwd * k
            px, py = view.pixels(r * c - f * s, np.full_like(r, -cm / 100), f * c + r * s + forward, w / h)
            px, py = px * w - .5, py * h - .5
            ok = (up < -.02) & (px > 0) & (px < w - 1) & (py > 0) & (py < h - 1)
            if ok.sum() < target.size * .1:
                continue
            p, q = a[py[ok].round().astype(int), px[ok].round().astype(int)], target[ok]
            p, q = p - p.mean(), q - q.mean()
            d = math.sqrt(float((p * p).sum() * (q * q).sum()))
            if d > 1:
                scores[cm, tilt] = float((p * q).sum()) / d
    if len(scores) < 20 or max(scores.values()) < .4:
        return None
    return scores
