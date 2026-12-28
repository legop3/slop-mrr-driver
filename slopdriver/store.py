"""Settings, and what it remembers, in SQLite files.

memory.sqlite has the settings and the log. Every MRR server is another building
with other rovers and people, so all it knows, its name, its mission and its keys
are kept per server: places/<server>/ has a memory.sqlite, photos and finds.
"""
import json
import os
import pathlib
import re
import shutil
import sqlite3
import time
import uuid
from urllib.parse import urlsplit

FREE_ROAM = "Explore on your own: see the whole place, look at interesting things, and be good company in chat."
DEFAULTS = {
    "mrr_url": "", "nickname": "SlopDriver", "cookie_user_id": "", "admin_token": "", "ui_password": "",
    "auto_connect": True, "run_mode": "drive", "mission_goal": "",
    "model": "qwen3.5-4b", "speed": 250, "speak_aloud": False, "chat_missions": True, "photos": True, "own_name": True, "own_goals": True, "sounds": True, "room_lights": True, "video_mode": "auto",
    "wheel_base_mm": 235,
}
HERE = ("nickname", "own_name", "mission_goal", "cookie_user_id", "admin_token")       # settings that belong to one server
OLD_GOALS = ("Be an independent MRR player", "Explore the surroundings and navigate")


def validate(changes, current):
    if not isinstance(changes, dict) or set(changes) - set(DEFAULTS):
        raise ValueError("Unknown settings")
    c = {**current, **changes}
    for k, limit in (("mrr_url", 500), ("nickname", 32), ("cookie_user_id", 35), ("admin_token", 2048),
                     ("ui_password", 128), ("mission_goal", 400), ("model", 40)):
        if not isinstance(c[k], str) or len(c[k]) > limit or any(ord(x) < 32 for x in c[k]):
            raise ValueError("Invalid " + k)
        if k not in ("ui_password", "admin_token"):
            c[k] = c[k].strip()
    c["mrr_url"] = c["mrr_url"].rstrip("/")
    if c["mrr_url"]:
        u = urlsplit(c["mrr_url"])
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.path or u.query or u.fragment:
            raise ValueError("MRR URL must be just the server address, like https://rover.example.com")
    if not c["nickname"]:
        raise ValueError("Nickname is required")
    if c["cookie_user_id"] and not re.fullmatch(r"cu_[a-f0-9]{32}", c["cookie_user_id"]):
        raise ValueError("Cookie identity must be cu_ followed by 32 lowercase hex characters")
    for k, lo, hi in (("speed", 60, 500), ("wheel_base_mm", 100, 600)):
        if type(c[k]) is not int or not lo <= c[k] <= hi:
            raise ValueError(f"{k} must be a whole number from {lo} to {hi}")
    for k in ("auto_connect", "speak_aloud", "chat_missions", "photos", "own_name", "own_goals", "sounds", "room_lights"):
        if type(c[k]) is not bool:
            raise ValueError("Invalid " + k)
    if c["run_mode"] not in ("drive", "observe", "paused"):
        raise ValueError("Invalid run mode")
    if c["video_mode"] not in ("auto", "snapshots"):
        raise ValueError("Invalid camera mode")
    return c


class Store:
    def __init__(self, path):
        self.root = pathlib.Path(path).parent
        self.main = sqlite3.connect(path)
        self.main.executescript("""
            CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, body TEXT);""")
        self.settings = dict(DEFAULTS)
        self._load(self.main, DEFAULTS)
        self._upgrade()
        self.enter()

    @staticmethod
    def folder_name(url):
        return re.sub(r"[^a-z0-9.-]", "_", urlsplit(url).netloc.lower()).strip(".") or "none"

    def _upgrade(self):
        """There used to be one memory for all servers. It goes to the one it is set to now."""
        places, new = self.root / "places", self.root / "places.new"
        if places.exists():
            return
        shutil.rmtree(new, ignore_errors=True)          # left by an upgrade that was cut off; the files move last
        folder = new / self.folder_name(self.settings["mrr_url"])
        folder.mkdir(parents=True)
        db = sqlite3.connect(folder / "memory.sqlite")
        self.main.backup(db)
        db.execute("DROP TABLE log")
        db.commit()
        db.close()
        os.replace(new, places)
        for name in ("photos", "finds"):
            if (self.root / name).exists():
                os.replace(self.root / name, places / folder.name / name)

    def enter(self):
        """Open the memory of the server in the settings; a new one if it was never there. Old connections stay usable."""
        self.folder = self.root / "places" / self.folder_name(self.settings["mrr_url"])
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "memory.sqlite")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT UNIQUE);""")
        # A key of its own for each: with a shared one, a server could pass for the driver on another.
        self.identity = self.get("identity") or uuid.uuid4().hex
        self.put("identity", self.identity)
        self.settings = {**self.settings, **{k: DEFAULTS[k] for k in HERE}}
        self._load(self.db, HERE)

    def _load(self, db, keys):
        row = db.execute("SELECT value FROM config WHERE key='settings'").fetchone()
        saved = json.loads(row and row[0] or "{}")
        # Settings saved by the pre-rewrite driver share this table.
        saved = {k: v for k, v in saved.items() if k in keys and not (k == "model" and ":" in str(v))}
        if str(saved.get("mission_goal", "")).startswith(OLD_GOALS):
            saved["mission_goal"] = ""
        for k, v in saved.items():
            try:
                self.settings = validate({k: v}, self.settings)
            except ValueError:
                pass

    def get(self, key):
        row = self.db.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO config VALUES (?,?)", (key, value))
        self.db.commit()

    def save(self, changes):
        new = validate(changes, self.settings)
        changed = {k for k in new if new[k] != self.settings[k]}
        old, self.settings = self.folder, new
        self.main.execute("INSERT OR REPLACE INTO config VALUES ('settings',?)", (json.dumps({k: v for k, v in new.items() if k not in HERE}),))
        self.main.commit()
        if self.folder_name(new["mrr_url"]) != old.name:
            self.enter()                # only what was typed in along with the address goes there, not the name and keys of the old place
            self.settings = {**self.settings, **{k: new[k] for k in changed if k in HERE}}
        self.put("settings", json.dumps({k: self.settings[k] for k in HERE}))
        return changed

    def public(self):
        secret = ("admin_token", "ui_password")
        return {**{k: v for k, v in self.settings.items() if k not in secret},
                **{"has_" + k: bool(self.settings[k]) for k in secret}}

    def log(self, kind, body):
        self.main.execute("INSERT INTO log(ts,kind,body) VALUES (?,?,?)",
                        (time.time(), kind, json.dumps(body, ensure_ascii=False, default=str)))
        self.main.execute("DELETE FROM log WHERE id < (SELECT MAX(id)-5000 FROM log)")
        self.main.commit()

    def facts(self, n=8):
        return [r[0] for r in self.db.execute("SELECT text FROM facts ORDER BY id DESC LIMIT ?", (n,))][::-1]

    def remember(self, text):
        text = " ".join(text.split())[:140]
        words = set(re.findall(r"\w+", text.lower()))
        if len(words) < 3:
            return False
        for old in self.facts(40):
            have = set(re.findall(r"\w+", old.lower()))
            if len(words & have) >= .7 * min(len(words), len(have)):
                return False
        self.db.execute("INSERT OR IGNORE INTO facts(text) VALUES (?)", (text,))
        self.db.execute("DELETE FROM facts WHERE id NOT IN (SELECT id FROM facts ORDER BY id DESC LIMIT 40)")
        self.db.commit()
        return True

    def forget_all(self):
        self.db.execute("DELETE FROM facts")
        self.db.commit()
