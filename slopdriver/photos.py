"""Its photo album, kept on this computer, and public links so that pictures show up in MRR chat.

The hosts need no account and delete the picture by themselves. Until then,
anyone with the link can see it. MRR shows a link as an image if it ends in .jpg.
"""
import pathlib
import re
import time

import aiohttp

HOSTS = {       # address, form fields, name of the file field; best first
    "envs.sh": ("https://envs.sh", {"expires": "72"}, "file"),
    "litterbox": ("https://litterbox.catbox.moe/resources/internals/api.php", {"reqtype": "fileupload", "time": "72h"}, "fileToUpload"),
    "tmpfile.link": ("https://tmpfile.link/api/upload", {}, "file"),            # 7 days
    "desu.si": ("https://desu.si/upload.php", {}, "files[]"),                   # 24 hours
}
LINK = re.compile(r"https://(?:[\w-]+\.)*(?:envs\.sh|catbox\.moe|tmpfile\.link|desu\.si)/[\w./%-]+\.jpe?g")
REST = 1800         # seconds a host is left alone after it failed
resting = {}


async def _upload(http, host, jpeg):
    url, fields, name = HOSTS[host]
    form = aiohttp.FormData()
    for k, v in fields.items():
        form.add_field(k, v)
    form.add_field(name, jpeg, filename="photo.jpg", content_type="image/jpeg")
    async with http.post(url, data=form, headers={"User-Agent": "slopdriver"}, timeout=aiohttp.ClientTimeout(total=12)) as r:
        text = await r.text()
        link = LINK.search(text.replace("\\/", "/"))
        if r.status != 200 or not link:
            raise RuntimeError(f"{r.status} {' '.join(text.split())[:60]}")
    return link[0]


async def upload(http, jpeg):
    """A public link from the first host that works."""
    errors = []
    for host in HOSTS:
        if time.monotonic() < resting.get(host, 0):
            continue
        try:
            return await _upload(http, host, jpeg)
        except Exception as e:
            resting[host] = time.monotonic() + REST
            errors.append(f"{host}: {str(e) or type(e).__name__}")
    raise RuntimeError("; ".join(errors) or "every picture host failed lately, trying again later")


class Album:
    """Every photo it took: files in a folder, the rest in the database."""

    def __init__(self, db, folder):
        self.db, self.folder = db, pathlib.Path(folder)
        db.execute("CREATE TABLE IF NOT EXISTS photos (id INTEGER PRIMARY KEY, ts REAL, caption TEXT, rover TEXT, link TEXT)")

    def add(self, jpeg, caption, rover, ts=None):
        self.folder.mkdir(parents=True, exist_ok=True)
        n = self.db.execute("INSERT INTO photos(ts, caption, rover, link) VALUES (?,?,?,'')", (ts or time.time(), caption, rover)).lastrowid
        try:
            self.file(n).write_bytes(jpeg)
        except OSError:
            self.db.rollback()
            raise
        self.db.commit()
        return n

    def file(self, n):
        return self.folder / f"{int(n)}.jpg"

    def link(self, n, link):
        self.db.execute("UPDATE photos SET link=? WHERE id=?", (link, n))
        self.db.commit()

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM photos").fetchone()[0]

    def list(self, n=500):
        """Newest first."""
        return [dict(zip(("id", "ts", "caption", "rover", "link"), r))
                for r in self.db.execute("SELECT id, ts, caption, rover, link FROM photos ORDER BY ts DESC LIMIT ?", (n,))]
