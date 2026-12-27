"""An index of the things it has found, each with small photos, kept for good.

The model gives the same thing another name in every other picture, so the
photos decide what is the same thing. Rather two entries for one thing than two
things in one: among hundreds, even a rare mistake would soon mix up them all.
Never people.
"""
import io
import json
import pathlib
import re
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

SKIP = re.compile(r"\b(persons?|people|man|men|woman|women|boys?|girls?|child(ren)?|kids?|baby|humans?|faces?|hands?|foot|feet|things)\b", re.I)
VIEWS, KEEP = 5, 300
FIT, PLAIN = 12, .93          # details that line up, or for plain things nearly the same colours


def crop(picture, box, margin=.06):
    """The boxed part (0..1000) of an opened picture, or None if it is too small, or nearly all of it."""
    x1, x2, y1, y2 = *sorted((box[0], box[2])), *sorted((box[1], box[3]))
    w, h, mx, my = *picture.size, (x2 - x1) * margin, (y2 - y1) * margin
    part = [max(0, x1 - mx) * w / 1000, max(0, y1 - my) * h / 1000, min(1000, x2 + mx) * w / 1000, min(1000, y2 + my) * h / 1000]
    if min(part[2] - part[0], part[3] - part[1]) < 60 or (x2 - x1) * (y2 - y1) > 700_000:
        return None
    im = picture.crop([round(v) for v in part])
    im.thumbnail((320, 320))
    return im


def looks(im):
    """What a photo is compared by: (where its details are, the details, colours)."""
    a = np.asarray(im.convert("RGB"))
    gray = cv2.cvtColor(np.asarray(im.convert("RGB").resize((256, max(32, round(256 * im.height / im.width))))), cv2.COLOR_RGB2GRAY)
    found, words = cv2.ORB_create(500, fastThreshold=7).detectAndCompute(gray, None)
    small = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    hues = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_RGB2HSV)], [0, 1, 2], (small.max(2) > 12).astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return np.float32([k.pt for k in found]).reshape(-1, 2), words, cv2.normalize(hues, hues).flatten()


def kind(name):
    return (re.findall(r"[a-z]+", name.lower()) or [""])[-1]


def alike(a, b, same_kind):
    """0 = something else, more = surer it is the same thing."""
    colour, fit = cv2.compareHist(a[2], b[2], cv2.HISTCMP_CORREL), 0
    if min(len(a[0]), len(b[0])) >= 12:
        pairs = [p[0] for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < .8 * p[1].distance]
        pairs = list({m.trainIdx: m for m in sorted(pairs, key=lambda m: -m.distance)}.values())       # each detail counts once
        if len(pairs) >= FIT:
            # Details that are alike turn up everywhere. In the same thing they are also arranged alike.
            shape, inside = cv2.estimateAffine2D(a[0][[m.queryIdx for m in pairs]], b[0][[m.trainIdx for m in pairs]], ransacReprojThreshold=8)
            if shape is not None and .1 < np.linalg.det(shape[:, :2]) < 10 and shape[0, 0] > .2 and shape[1, 1] > .2:      # not mirrored, squashed or on its side
                fit = int(inside.sum())
    return fit + 10 * colour if fit >= FIT and colour > .1 or same_kind and colour > PLAIN else 0


class Finds:
    def __init__(self, db, folder):
        self.db, self.folder = db, pathlib.Path(folder)
        db.execute("CREATE TABLE IF NOT EXISTS finds (id INTEGER PRIMARY KEY, first REAL, last REAL, times INTEGER, rover TEXT, names TEXT, views TEXT, best INTEGER)")
        self.items = {}
        for n, first, last, times, rover, names, views, best in db.execute("SELECT * FROM finds"):
            self.items[n] = {"first": first, "last": last, "times": times, "rover": rover, "names": Counter(json.loads(names)),
                             "views": json.loads(views), "best": best, "looks": {}}

    def file(self, n, view=None):
        item = self.items[n]
        return self.folder / f"{int(n)}-{item['best'] if view is None else int(view)}.jpg"

    def name(self, n):
        """What it was called most."""
        return self.items[n]["names"].most_common(1)[0][0]

    def recognise(self, picture, things):
        """[(photo, looks, number of the known thing or None, others that are the same) or None] for each (name, box). Takes a while."""
        out, taken = [], set()
        with Image.open(io.BytesIO(picture)) as im:
            for name, box in things:
                photo = None if SKIP.search(name) else crop(im, box)
                if not photo:
                    out.append(None)
                    continue
                look = looks(photo)
                scores = {n: max((alike(look, self._looks(n, v), kind(name) in map(kind, list(item["names"]))) for v in range(len(item["views"]))), default=0)
                          for n, item in list(self.items.items()) if n not in taken}          # two things in one picture are two things
                best = max(scores, key=scores.get, default=None)
                known = best if best is not None and scores[best] else None
                taken.add(known)
                out.append((photo, look, known, [n for n, v in scores.items() if n != known and v > FIT + 14]))
        return out

    def _looks(self, n, view):
        seen = self.items[n]["looks"]
        if view not in seen:
            try:
                with Image.open(self.file(n, view)) as im:
                    seen[view] = looks(im)
            except OSError:
                seen[view] = np.zeros((0, 2), np.float32), None, np.zeros(192, np.float32)
        return seen[view]

    def merge(self, n, others):
        """They turned out to be photos of one thing."""
        item = self.items[n]
        for o in others:
            if o == n or o not in self.items:
                continue
            old = self.items[o]
            item["names"].update(old["names"])
            item.update(times=item["times"] + old["times"], first=min(item["first"], old["first"]))
            for v, size in enumerate(old["views"]):
                if len(item["views"]) < VIEWS and self.file(o, v).exists():
                    self.file(o, v).replace(self.file(n, len(item["views"])))
                    item["views"].append(size)
            item["best"] = max(range(len(item["views"])), key=item["views"].__getitem__)
            self._drop(o)

    def add(self, name, photo, look, known, rover, others=()):
        """Write down a sighting. Returns the number of the thing."""
        now, name = time.time(), name.strip().lower()[:40]
        if known not in self.items:
            known = self.db.execute("INSERT INTO finds(first, times) VALUES (?, 0)", (now,)).lastrowid
            self.items[known] = {"first": now, "times": 0, "names": Counter(), "views": [], "best": 0, "looks": {}}
        self.merge(known, others)
        item = self.items[known]
        item["names"][name] += 1
        item.update(last=now, times=item["times"] + 1, rover=rover)
        size, sizes = photo.width * photo.height, item["views"]
        # A few photos from different sides, the largest one to show.
        if len(sizes) < VIEWS and all(alike(look, self._looks(known, v), False) < 60 for v in range(len(sizes))):
            spot = len(sizes)
            sizes.append(size)
        else:
            spot = item["best"] if sizes and size > 1.3 * sizes[item["best"]] else None
        if spot is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            sizes[spot] = size
            photo.convert("RGB").save(self.file(known, spot), "JPEG", quality=88)
            item["looks"][spot] = look
            item["best"] = max(range(len(sizes)), key=sizes.__getitem__)
        self.db.execute("UPDATE finds SET first=?, last=?, times=?, rover=?, names=?, views=?, best=? WHERE id=?",
                        (item["first"], now, item["times"], rover, json.dumps(item["names"]), json.dumps(sizes), item["best"], known))
        while len(self.items) > KEEP:
            self._drop(min((n for n in self.items if n != known), key=lambda n: (self.items[n]["times"], self.items[n]["last"])))
        self.db.commit()
        return known

    def _drop(self, n):
        for view in range(len(self.items[n]["views"])):
            self.file(n, view).unlink(missing_ok=True)
        del self.items[n]
        self.db.execute("DELETE FROM finds WHERE id=?", (n,))

    def about(self, n):
        i = self.items[n]
        return {"id": n, "name": self.name(n), "also": [k for k, _ in i["names"].most_common(4)[1:]], "first": i["first"], "last": i["last"],
                "times": i["times"], "rover": i["rover"], "photos": sorted(range(len(i["views"])), key=lambda v: v != i["best"])}

    def list(self):
        """Newest first. A thing seen only once may have been a mistake."""
        return [self.about(n) for n, i in sorted(list(self.items.items()), key=lambda p: -p[1]["last"]) if i["times"] > 1]
