"""Writes down everything that happens, so that any moment can be looked at afterwards.

One folder per hour: log.jsonl with a line per happening, and the pictures those
lines name. It only listens; if writing fails, driving goes on without it.
"""
import hashlib
import json
import logging
import pathlib
import shutil
import time

log = logging.getLogger("recorder")


class Recorder:
    def __init__(self, folder, limit_gb=10, keep_free_gb=5):
        self.root, self.limit, self.keep_free = pathlib.Path(folder), limit_gb * 1e9, keep_free_gb * 1e9
        self.dir = self.file = None
        self.hour, self.known, self.saved, self.paused = "", {}, set(), False

    def write(self, kind, **data):
        self._safely(self._line, kind, data)

    def changes(self, kind, data, **more):
        """Only what is different from last time; the first line in a folder has everything."""
        self._safely(self._changes, kind, data, more)

    def picture(self, jpeg):
        """Keep a picture and return its file name. The same picture is stored once."""
        return self._safely(self._picture, jpeg) if jpeg else None

    def close(self):
        if self.file:
            self.file.close()
        self.file, self.hour = None, ""

    def _safely(self, do, *args):
        if self.limit <= 0:
            return None
        try:
            if self._ready():
                return do(*args)
        except (OSError, ValueError, TypeError) as e:
            log.warning("Not recorded: %s", e)
        return None

    def _ready(self):
        hour = time.strftime("%Y%m%d-%H")
        if hour != self.hour:
            self.close()
            self.hour = hour
            self.root.mkdir(parents=True, exist_ok=True)
            self._tidy()
            self.paused = shutil.disk_usage(self.root).free < self.keep_free
            if self.paused:
                log.warning("Not recording for an hour: the disk is nearly full")
                return False
            self.dir = self.root / hour
            self.dir.mkdir(exist_ok=True)
            self.file = open(self.dir / "log.jsonl", "a", encoding="utf-8", buffering=1)
            self.known, self.saved = {}, set()
        return not self.paused

    def _tidy(self):
        """Delete the oldest hours beyond the size limit. Only folders this class made."""
        folders = sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "log.jsonl").exists())
        sizes = {p: sum(f.stat().st_size for f in p.iterdir()) for p in folders}
        while folders and sum(sizes[p] for p in folders) > self.limit:
            shutil.rmtree(folders.pop(0))

    def _line(self, kind, data):
        self.file.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, ensure_ascii=False, default=str) + "\n")

    def _changes(self, kind, data, more):
        old = self.known.get(kind, {})
        new = {k: v for k, v in data.items() if k not in old or old[k] != v}
        if new:
            self.known[kind] = dict(data)
            self._line(kind, {**more, "changed": new})

    def _picture(self, jpeg):
        name = hashlib.sha1(jpeg).hexdigest()[:16] + ".jpg"
        if name not in self.saved:
            (self.dir / name).write_bytes(jpeg)
            self.saved.add(name)
        return name

    def call(self, system, text, pictures, answer, error, **facts):
        """One question to the model with everything it was given. Long instructions are written once per folder."""
        key = "instructions-" + hashlib.sha1(system.encode()).hexdigest()[:8]
        self.changes("instructions", {**self.known.get("instructions", {}), key: system})
        self.write("model", instructions=key, prompt=text, pictures=[[caption, self.picture(jpeg)] for caption, jpeg in pictures],
                   answer=answer, error=error, **facts)
