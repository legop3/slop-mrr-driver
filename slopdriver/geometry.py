"""Turn a pixel the model pointed at into a heading and distance on the floor.

Bearings are degrees, positive to the LEFT (same as rover heading).
Image coordinates are normalised 0..1 from the top left.
"""
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Lens:
    hfov: float = 110.0      # horizontal field of view, degrees
    model: str = "pinhole"   # or "fisheye" (equidistant), for very wide lenses
    height: float = 0.11     # camera height above the floor, metres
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

    def floor_point(self, x, y, aspect):
        """(bearing, distance) of the floor at an image point. Distance is inf at or above the horizon."""
        right, up, fwd = self.ray(x, y, aspect)
        flat = math.hypot(right, fwd)
        distance = self.height * flat / -up if up < -1e-6 else math.inf
        return math.degrees(math.atan2(-right, fwd)), distance


def blocked_after(lens, box, target, aspect, half=.2):
    """How far the rover can go toward a floor spot before a boxed thing is in its way, in metres.

    box is x1, y1, x2, y2 and target x, y, all 0..1. half is half the rover's
    width with a little room. inf when the thing stands clear of the path.
    """
    bearing, reach = lens.floor_point(*target, aspect)
    first, (x1, y1, x2, y2) = math.inf, box
    for i in range(17):
        b, d = lens.floor_point(x1 + (x2 - x1) * i / 16, max(y1, y2), aspect)
        if math.isfinite(d):
            off = math.radians(b - bearing)
            along = d * math.cos(off)
            if 0 < along < reach + half and abs(d * math.sin(off)) < half:
                first = min(first, along)
    return first


def _gray(jpeg, width=160):
    with Image.open(io.BytesIO(jpeg)) as im:
        im = im.convert("L")
        return np.asarray(im.resize((width, round(width * im.height / im.width))), dtype=np.float32)


def fit_lens(before, after, turned):
    """Measure the lens from the rover's own turn on the spot.

    `turned` is the odometry heading change in degrees (left positive). Every
    candidate lens predicts how the picture should have shifted; the best match
    wins. Returns (hfov, model, score) or None when the pictures can't tell.
    """
    if not 8 <= abs(turned) <= 40:
        return None
    a, b = _gray(before), _gray(after)
    if a.shape != b.shape:
        return None
    h, w = b.shape
    # Middle of the picture only: real rovers have padded arms at both sides.
    # Upper part only: nearby floor shifts from parallax, not just rotation.
    ys, xs = np.mgrid[int(h * .08):int(h * .52), int(w * .2):int(w * .8)]
    u, v = 2 * (xs + .5) / w - 1, (2 * (ys + .5) / h - 1) * h / w
    s, c = math.sin(math.radians(turned)), math.cos(math.radians(turned))
    target = b[ys, xs]
    scores = []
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
            ok = ok & (px > w * .17) & (px < w * .83) & (py >= 0) & (py < h - 1)
            if ok.sum() < target.size * .25:
                continue
            p = a[py[ok].round().astype(int), px[ok].round().astype(int)]
            q = target[ok]
            p, q = p - p.mean(), q - q.mean()
            d = math.sqrt(float((p * p).sum() * (q * q).sum()))
            if d > 1:
                scores.append((float((p * q).sum()) / d, fov, model))
    if len(scores) < 5:
        return None
    best = max(scores)
    # A flat score curve means a blank wall: nothing was measured.
    if best[0] < .7 or best[0] - float(np.median([x[0] for x in scores])) < .12:
        return None
    return best[1], best[2], round(best[0], 3)
