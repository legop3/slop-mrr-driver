"""Settings and small durable facts, in one SQLite file."""
import json
import re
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
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, body TEXT);""")
        self.identity = self.get("identity") or uuid.uuid4().hex
        self.put("identity", self.identity)
        self.settings = dict(DEFAULTS)
        saved = json.loads(self.get("settings") or "{}")
        # Settings saved by the pre-rewrite driver share this table.
        saved = {k: v for k, v in saved.items() if k in DEFAULTS and not (k == "model" and ":" in str(v))}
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
        self.settings = new
        self.put("settings", json.dumps(new))
        return changed

    def public(self):
        secret = ("admin_token", "ui_password")
        return {**{k: v for k, v in self.settings.items() if k not in secret},
                **{"has_" + k: bool(self.settings[k]) for k in secret}}

    def log(self, kind, body):
        self.db.execute("INSERT INTO log(ts,kind,body) VALUES (?,?,?)",
                        (time.time(), kind, json.dumps(body, ensure_ascii=False, default=str)))
        self.db.execute("DELETE FROM log WHERE id < (SELECT MAX(id)-5000 FROM log)")
        self.db.commit()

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
