import io
import sqlite3

import numpy as np
from PIL import Image, ImageFilter

from slopdriver.finds import Finds, crop


def thing(seed, tint):
    """Something with a pattern of its own."""
    a = np.random.default_rng(seed).integers(0, 255, (12, 12, 3)).astype(float) * .6 + np.array(tint) * .4
    return Image.fromarray(a.astype(np.uint8)).resize((260, 260), Image.NEAREST).filter(ImageFilter.GaussianBlur(1))


def scene(*things):
    im = Image.new("RGB", (960, 720), (90, 90, 90))
    boxes = []
    for (t, x, size) in things:
        im.paste(t.resize((size, size)), (x, 200))
        boxes.append([round(x / .96), round(200 / .72), round((x + size) / .96), round((200 + size) / .72)])
    out = io.BytesIO()
    im.save(out, "JPEG")
    return out.getvalue(), boxes


RED, BLUE = thing(1, (255, 0, 0)), thing(2, (0, 0, 255))


def see(finds, picture, *named):
    return [r and finds.add(n, r[0], r[1], r[2], "R", r[3]) for (n, _), r in zip(named, finds.recognise(picture, named))]


def test_the_same_thing_is_known_by_any_name(tmp_path):
    db = sqlite3.connect(tmp_path / "f.sqlite")
    finds = Finds(db, tmp_path / "finds")
    picture, (a, b) = scene((RED, 100, 260), (BLUE, 500, 260))
    red, blue = see(finds, picture, ("bean bag", a), ("box", b))
    assert red != blue and finds.list() == []                   # once may have been a mistake
    picture, (b, a) = scene((BLUE, 60, 220), (RED, 600, 220))
    assert see(finds, picture, ("crate", b), ("bean bag", a)) == [blue, red]
    again = Finds(db, tmp_path / "finds")                       # kept for good
    assert see(again, picture, ("cushion", a)) == [red]
    top = again.list()[0]
    assert (top["name"], top["also"], top["times"]) == ("bean bag", ["cushion"], 3) and again.file(red).exists()


def test_people_and_specks_are_left_out(tmp_path):
    finds = Finds(sqlite3.connect(":memory:"), tmp_path)
    picture, (a,) = scene((RED, 100, 260))
    assert finds.recognise(picture, [("man in blue", a), ("ball", [10, 10, 30, 30])]) == [None, None]
    assert crop(Image.open(io.BytesIO(picture)), [0, 0, 1000, 1000]) is None


def test_two_entries_of_one_thing_become_one(tmp_path):
    finds = Finds(sqlite3.connect(":memory:"), tmp_path)
    picture, (a, b) = scene((RED, 100, 260), (BLUE, 500, 260))
    first, = see(finds, picture, ("bean bag", a))
    photo, look, *_ = finds.recognise(picture, [("sack", a)])[0]
    second = finds.add("sack", photo, look, None, "R")
    other, = see(finds, picture, ("box", b))
    assert second != first
    kept, = see(finds, picture, ("sack", a))
    assert set(finds.items) == {kept, other} and finds.items[kept]["times"] == 3 and finds.name(kept) == "sack"


def test_the_index_stays_small(tmp_path, monkeypatch):
    monkeypatch.setattr("slopdriver.finds.KEEP", 2)
    finds = Finds(sqlite3.connect(":memory:"), tmp_path)
    for seed in range(3, 7):
        picture, (a,) = scene((thing(seed, [(250, 0, 0), (0, 250, 0), (0, 0, 250), (250, 250, 0)][seed - 3]), 100, 260))
        see(finds, picture, (f"toy {seed}", a))
    assert len(finds.items) == 2 and len(list(tmp_path.iterdir())) == 2
