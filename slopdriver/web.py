"""Local dashboard and its small JSON API."""
import asyncio
import hmac
import json
import pathlib
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from .llm import MODELS


@web.middleware
async def guard(request, handler):
    if request.path == "/health":
        return await handler(request)
    password = request.app["agent"].cfg["ui_password"]
    if password:
        try:
            given = aiohttp.BasicAuth.decode(request.headers.get("Authorization", ""))
            ok = given.login == "driver" and hmac.compare_digest(given.password.encode(), password.encode())
        except ValueError:
            ok = False
        if not ok:
            return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="SlopDriver"'})
    if request.method == "POST":
        # A custom header plus an origin check stops other websites from steering the rover.
        origin = request.headers.get("Origin")
        if request.headers.get("X-Driver-Request") != "1" or origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
    response = await handler(request)
    response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"})
    return response


async def page(request):
    return web.FileResponse(pathlib.Path(__file__).with_name("dashboard.html"))


async def state(request):
    return web.json_response(request.app["agent"].status())


async def settings(request):
    a = request.app["agent"]
    return web.json_response({"settings": a.store.public(), "models": {k: v["label"] for k, v in MODELS.items()}})


async def seen(request):
    """By number, so that the page never gets another picture than the marks it has."""
    data = request.app["agent"].picture(int(request.query["id"]) if request.query.get("id", "").isdecimal() else 0)
    if data is None:
        raise web.HTTPNotFound()
    return web.Response(body=data, content_type="image/jpeg")


async def album(request):
    return web.json_response(request.app["agent"].album.list())


async def photo(request):
    file = request.app["agent"].album.file(request.match_info["id"])
    if not file.exists():
        raise web.HTTPNotFound()
    return web.FileResponse(file)


async def finds(request):
    return web.json_response(request.app["agent"].finds.list())


async def find(request):
    index, n, view = request.app["agent"].finds, int(request.match_info["id"]), request.query.get("view", "")
    if n not in index.items or not (file := index.file(n, int(view) if view.isdecimal() else None)).exists():
        raise web.HTTPNotFound()
    return web.FileResponse(file)


async def about(request):
    index, n = request.app["agent"].finds, int(request.match_info["id"])
    if n not in index.items:
        raise web.HTTPNotFound()
    return web.json_response(index.about(n))


async def live(request):
    """Pushes every camera picture (binary) and what the driver is doing (text) as it happens."""
    origin = request.headers.get("Origin")
    if origin and urlsplit(origin).netloc != request.host:
        raise web.HTTPForbidden()
    a, ws = request.app["agent"], web.WebSocketResponse(heartbeat=10)
    await ws.prepare(request)
    request.app["viewers"].add(ws)

    async def push():
        # A slow viewer holds up the next send, so it skips pictures instead of falling behind.
        seq, before = -1, ""
        while True:
            now = json.dumps(a.now(), default=str)
            if now != before:
                before = now
                await ws.send_str(now)
            if a.mrr.frame and a.mrr.frame_seq != seq:
                seq = a.mrr.frame_seq
                await ws.send_bytes(a.mrr.frame)
            await asyncio.sleep(.04)
    pushing = asyncio.create_task(push())
    try:
        async for _ in ws:
            pass
    finally:
        pushing.cancel()
        await asyncio.gather(pushing, return_exceptions=True)
        request.app["viewers"].discard(ws)
    return ws


async def goodbye(app):
    for ws in list(app["viewers"]):
        await ws.close()


async def action(request):
    a = request.app["agent"]
    try:
        p = await request.json()
        op = p.get("op")
        a.rec.write("operator", op=op, **({"changed": sorted(p.get("settings") or {})} if op == "settings" else {"text": p.get("text")}))
        if op == "stop":
            a.store.save({"run_mode": "paused"})
            await a.void("stopped by the operator")
        elif op in ("drive", "observe"):
            await a.void("mode changed")
            a.store.save({"run_mode": op, "auto_connect": True})
        elif op == "mission":
            a.new_mission(str(p.get("text", "")))
        elif op == "rover":
            await a.choose_rover(str(p.get("id", "")))
        elif op == "new_goal":
            a.end_goal()
        elif op == "settings":
            changed = a.store.save(p.get("settings") or {})
            if "nickname" in changed and "own_name" not in changed:
                a.store.save({"own_name": False})       # a name typed in by hand stays
            if changed & {"mrr_url", "nickname", "cookie_user_id", "admin_token"}:
                await a.void("settings changed")
                await a.mrr.disconnect()
            a.apply_settings()
        elif op == "connect":
            a.store.save({"auto_connect": bool(p.get("on"))})
        elif op == "chat":
            await a.mrr.say(str(p.get("text", "")).strip()[:300])
        elif op == "forget":
            a.store.forget_all()
        else:
            raise ValueError("Unknown operation")
        a.apply_settings()
        return web.json_response({"ok": True})
    except Exception as e:
        return web.json_response({"error": str(e) or type(e).__name__}, status=400)


def make_app(agent):
    app = web.Application(middlewares=[guard], client_max_size=65536)
    app["agent"], app["viewers"] = agent, set()
    app.on_shutdown.append(goodbye)
    app.add_routes([web.get("/", page), web.get("/api/state", state), web.get("/api/settings", settings),
                    web.get("/api/live", live), web.get("/api/seen.jpg", seen),
                    web.get("/api/photos", album), web.get(r"/api/photo/{id:\d+}.jpg", photo),
                    web.get("/api/finds", finds), web.get(r"/api/find/{id:\d+}.jpg", find), web.get(r"/api/find/{id:\d+}", about),
                    web.post("/api/action", action), web.get("/health", health)])
    return app


async def health(request):
    return web.json_response({"ok": True})
