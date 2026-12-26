"""Puts a camera picture on a free public host so its link shows as an image in MRR chat.

Litterbox needs no account and deletes the file after the time asked for.
Anyone with the link can see the picture until then.
"""
import re

import aiohttp

HOST = "https://litterbox.catbox.moe/resources/internals/api.php"
LINK = re.compile(r"https://litter\.catbox\.moe/\w+\.jpg")


async def upload(http, jpeg, keep="72h"):
    form = aiohttp.FormData()
    form.add_field("reqtype", "fileupload")
    form.add_field("time", keep)
    form.add_field("fileToUpload", jpeg, filename="photo.jpg", content_type="image/jpeg")
    async with http.post(HOST, data=form, headers={"User-Agent": "slopdriver"},
                         timeout=aiohttp.ClientTimeout(total=20)) as r:
        link = (await r.text()).strip()
        if r.status != 200 or not LINK.fullmatch(link):
            raise RuntimeError(f"Picture host said {r.status}: {link[:80]}")
    return link
