"""A normal MRR client: session, permissions, sensors, chat, commands, camera."""
import asyncio
import contextlib
import io
import logging
import time
from collections import deque
from urllib.parse import urljoin, urlsplit

import aiohttp
import jsonpatch
import socketio
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from PIL import Image

log = logging.getLogger("mrr")
SENSES = "encoderCountsLeft", "encoderCountsRight", "bumpsAndWheelDrops", "lightBumper"      # it can't drive without these


def shrink(image, size=(960, 720)):
    image.thumbnail(size)
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=85)
    return out.getvalue()


def _shrink_bytes(data):
    with Image.open(io.BytesIO(data)) as im:
        return shrink(im)


class MRR:
    def __init__(self, settings, identity, http, event):
        self.settings, self.identity, self.http, self.event = settings, identity, http, event
        # MRR greets with a 5 MB picture in depth from its Kinect, and by default the connection breaks on anything over 4 MB.
        self.sio = socketio.AsyncClient(reconnection=False, request_timeout=8, websocket_extra_options={"max_msg_size": 64 << 20})
        self.on_sensors = self.on_assignment = lambda *a: None
        self.on_permission_lost = self.rec = None
        self.rover, self.chat_seq = None, 0
        self.unfit = set()                    # rovers that turned out to lack sensors
        self._clear()
        self._bind()

    def _clear(self):
        self.session, self.rev = None, None
        self.chat = deque(maxlen=60)          # chat_seq keeps counting across reconnects
        self._forget_rover()

    def _forget_rover(self):
        self.sensors, self.sensor_at, self._sensor_ts = {}, 0, None
        self.live_state, self.live_dock = None, None
        self.frame, self.frame_at, self.frame_seq, self.media, self._snap_ts = None, 0, 0, "off", 0
        self.results = {}

    # ---- session -----------------------------------------------------------
    @property
    def connected(self):
        return self.sio.connected

    @property
    def roster(self):
        return [r for r in (self.session or {}).get("roster") or [] if isinstance(r, dict)]

    @property
    def assigned(self):
        return str(((self.session or {}).get("assignment") or {}).get("roverId") or "") or None

    @property
    def info(self):
        return next((r for r in self.roster if str(r.get("id")) == self.rover), {})

    @property
    def state(self):
        return self.live_state if self.live_state is not None else self.info.get("roverState") or {}

    @property
    def dock(self):
        return self.live_dock or self.state.get("dockingStatus") or self.info.get("docking") or {}

    def roomba(self, rid):
        """Only Roombas report a battery calibration in mAh. Others lack the bumpers and wheel counts."""
        r = next((r for r in self.roster if str(r.get("id")) == rid), {})
        return rid not in self.unfit and type((r.get("battery") or {}).get("full")) in (int, float)

    def wants_another(self):
        """The server picks the rover. Ask for one only if it isn't a Roomba, or as an admin, who never gets one assigned."""
        if self.assigned:
            return not self.roomba(self.assigned)
        return (self.session or {}).get("role") in ("admin", "lockdown")

    def closed(self):
        """Why the server gives this user no rover at all now, or ""."""
        s = self.session or {}
        ok = {"admin": ("admin", "lockdown"), "lockdown": ("lockdown",)}.get(s.get("mode"))
        if not ok or s.get("role") in ok:
            return ""
        if s.get("serverMode") == "restricted":         # whoever is let in is told it is open, the others that it is for admins
            return "MRR is in restricted mode and " + ("the identity key in Settings" if self.settings["cookie_user_id"] else "the driver's own identity key") + " is not allowed in it"
        return "MRR is in " + s["mode"] + " mode, which is for admins only"

    def left_out(self):
        s = self.session or {}
        return s.get("role") == "user" and not self.assigned and (s.get("assignment") or {}).get("status") != "waiting"

    def check_senses(self):
        if self.rover and self.sensors and any(self.sensors.get(k) is None for k in SENSES) and self.rover not in self.unfit:
            self.unfit.add(self.rover)
            self.event("rover", text=f"{self.rover} lacks the sensors of a Roomba, looking for another")

    def permitted(self):
        s = self.session or {}
        return bool(self.connected and self.rover and self.assigned == self.rover
                    and (self.info.get("permissions") or {}).get("canControl") is True
                    and s.get("role") != "spectator" and s.get("operatingMode") == "rover")

    def may(self, what):
        """Does the server let this user do it? Old servers don't say; then trying is the only way to know."""
        return ((self.session or {}).get("permissions") or {}).get(what) is True

    def lights_off(self):
        """Room lights that are off and that it may switch."""
        home = (self.session or {}).get("homeAssistant") or {}
        if not self.may("activities.control") or not home.get("connected") or (home.get("lightPolicy") or {}).get("locked"):
            return []
        return [e for e in home.get("entities") or [] if e.get("available") and e.get("state") == "off"]

    async def light_on(self, light):
        if light.get("supportsColor"):
            await self.call("homeAssistant:lightWhite", {"entityId": light["id"]})      # this switches it on too
        else:
            await self.call("homeAssistant:setState", {"entityId": light["id"], "state": "on"})

    def docked(self):
        return self.state.get("docked") is True or self.dock.get("phase") in ("docked", "charging")

    def dock_busy(self):
        return self.dock.get("phase") in ("undocking", "seeking", "assisting") or self.state.get("docking") is True

    def can_move(self):
        s = self.state
        return (not self.docked() and not self.dock_busy() and s.get("drivingMode") is not False
                and self.dock.get("movementLocked") is not True)

    def battery(self):
        b = self.state.get("battery") or {}
        shown = self.info.get("batteryState") or {}
        pct = shown.get("percentDisplay", b.get("percent"))
        return {"percent": pct if type(pct) in (int, float) else None,
                "low": bool(b.get("needsCharge") or b.get("low") or shown.get("needsCharge") or shown.get("warnActive")),
                "critical": bool(b.get("critical") or shown.get("urgentActive")),
                "charging": bool(b.get("charging")) or self.dock.get("phase") == "charging"}

    def seeing(self):
        """Is the picture recent enough to drive by? Snapshots only come about once a second."""
        return self.frame is not None and time.monotonic() - self.frame_at < (2 if self.media == "webrtc" else 4)

    def blocked(self):
        """Why wheels may not turn right now, or an empty string."""
        now = time.monotonic()
        if not self.permitted():
            return "not your turn to drive"
        if not self.can_move():
            return "the rover is docking or docked"
        if self.sensor_at and now - self.sensor_at > 1.5:
            return "sensor data stopped arriving"
        if not self.seeing():
            return "camera picture stopped arriving"
        return ""

    def _bind(self):
        s = self.sio

        @s.on("session:sync")
        async def sync(snapshot, revision):
            self.session, self.rev = snapshot, revision
            await self._session_changed()

        @s.on("session:patch")
        async def patch(msg):
            try:
                if self.session is None or msg["revision"] != self.rev + 1:
                    raise ValueError("revision gap")
                self.session = jsonpatch.apply_patch(self.session, msg["operations"], in_place=False)
                self.rev = msg["revision"]
            except Exception:
                if self.session is not None:
                    self.session = None
                    await s.emit("session:resync")
                return
            await self._session_changed()

        @s.on("sensorFrame")
        async def sensor(d):
            if not self.rover or str(d.get("roverId")) != self.rover:
                return
            ts = (d.get("frame") or {}).get("ts")
            if isinstance(ts, (int, float)):
                if self._sensor_ts is not None and ts <= self._sensor_ts:
                    return
                self._sensor_ts = ts
            self.sensors, self.sensor_at = d.get("sensors") or {}, time.monotonic()
            self.on_sensors(self.sensors)

        @s.on("roverState")
        async def state(d):
            if str(d.get("roverId")) == self.rover:
                self.live_state = d.get("state") or {}
                if self.rec:
                    self.rec.changes("rover state", self.live_state)
                if isinstance(self.live_state.get("dockingStatus"), dict):
                    self.live_dock = self.live_state["dockingStatus"]

        @s.on("dockingState")
        async def docking(d):
            if str(d.get("roverId")) == self.rover:
                self.live_dock = d.get("docking") or {}

        @s.on("commandAck")
        async def ack(d):
            if str(d.get("roverId")) == self.rover and d.get("id") and d.get("status") not in (None, "ok", "success"):
                self.results[str(d["id"])] = str(d.get("error") or d["status"])[:160]
                while len(self.results) > 30:
                    self.results.pop(next(iter(self.results)))

        @s.on("chat:init")
        async def chat_init(messages):
            self.chat.clear()
            for m in (messages if isinstance(messages, list) else [])[-20:]:
                self._add_chat(m, seen=True)

        @s.on("chat:message")
        async def chat(m):
            self._add_chat(m)

        @s.on("roverSnapshot:frame")
        async def snap(meta, data):
            ts = meta.get("ts")
            if self.media != "snapshots" or str(meta.get("id")) != self.rover or not isinstance(ts, (int, float)) or ts <= self._snap_ts:
                return
            self._snap_ts = ts
            with contextlib.suppress(OSError):
                self.set_frame(await asyncio.to_thread(_shrink_bytes, bytes(data)))

        @s.on("session:duplicateIdentity")
        async def duplicate(*_):
            self.event("error", text="Another client is using this MRR identity")

        @s.event
        async def disconnect(*_):
            self.event("connection", text="Disconnected from MRR")

    def _add_chat(self, m, seen=False):
        if not isinstance(m, dict) or m.get("hidden") or not m.get("text"):
            return
        mine = (m.get("socketId") and m.get("socketId") == (self.session or {}).get("socketId")
                or m.get("nickname") == self.settings["nickname"])
        if not mine and not seen:
            self.chat_seq += 1
        if not seen:
            self._note("chat", name=m.get("nickname"), text=m["text"], mine=bool(mine), bot=bool(m.get("bot")))
        self.chat.append({"seq": 0 if mine or seen else self.chat_seq, "name": str(m.get("nickname") or "Unknown")[:32],
                          "text": str(m["text"])[:300], "mine": bool(mine), "bot": bool(m.get("bot")), "at": 0 if seen else time.monotonic()})

    async def _session_changed(self):
        if self.rec:
            self.rec.changes("state", {"rover": self.assigned, "permitted": self.permitted(), "mode": (self.session or {}).get("mode"), "roster": self.roster})
        if self.rover and not self.permitted() and self.on_permission_lost:
            await self.on_permission_lost()

    def _note(self, kind, **data):
        if self.rec:
            self.rec.write(kind, **data)

    async def call(self, event, payload, timeout=5):
        try:
            reply = await self.sio.call(event, payload, timeout=timeout)
        except Exception as e:
            self._note("sent", what=event, data=payload, reply=repr(e))
            raise
        # The video reply holds an access token.
        self._note("sent", what=event, data=payload, reply="(token)" if event == "video:request" else reply)
        if not isinstance(reply, dict) or reply.get("error"):
            raise RuntimeError(str(reply.get("error") if isinstance(reply, dict) else reply)[:200])
        return reply

    async def connect(self):
        s = self.settings
        self._clear()
        await self.sio.connect(s["mrr_url"], transports=["websocket", "polling"], wait_timeout=10, auth={
            "nickname": s["nickname"], "identitySurface": "driver", "role": "user", "operatingMode": "rover",
            "cookieUserId": s["cookie_user_id"] or "cu_" + self.identity,
            "adminSessionToken": s["admin_token"] or None, "overseerEnabled": False})
        await self.call("nickname:set", {"nickname": s["nickname"]})
        await self.sio.emit("session:resync")
        self.event("connection", text="Connected to MRR")

    async def disconnect(self):
        if self.connected:
            if self.rover:
                with contextlib.suppress(Exception):
                    await self.call("session:releaseControl", {"roverId": self.rover}, 3)
            await self.sio.disconnect()
        self.rover = None

    def candidates(self):
        """Usable rovers, best first."""
        def rank(r):
            b = r.get("batteryState") or {}
            helping = r.get("needsHelp") or ((r.get("roverState") or {}).get("help") or {}).get("needed")
            return (bool(helping), len((r.get("turn") or {}).get("queue") or ()), bool(b.get("needsCharge") or b.get("urgentActive")), not r.get("media"),
                    -(b.get("percentDisplay") or 50))
        ok = [r for r in self.roster if self.roomba(str(r.get("id"))) and not r.get("locked")
              and (not (r.get("private") or {}).get("enabled") or (r.get("private") or {}).get("open"))]
        return sorted(ok, key=rank)

    async def request_rover(self, rid):
        reply = await self.call("session:requestControl", {"roverId": rid})
        if reply.get("success") is not True:
            raise RuntimeError("MRR did not grant the rover")

    async def rename(self, name):
        """Change the nickname without reconnecting. Returns the name the server settled on."""
        reply = await self.call("nickname:set", {"nickname": name})
        if reply.get("success") is not True or not reply.get("nickname"):
            raise RuntimeError("the server did not confirm it")
        return str(reply["nickname"])[:32]

    async def say(self, text, aloud=False):
        # It has to say so when a message is not to be spoken: MRR speaks whatever comes without that.
        payload = {"text": text, "bot": True, "tts": {"speak": bool(aloud and self.permitted()), "interruptOwn": False}}
        await self.call("chat:send", payload)

    async def command(self, kind, data=None):
        reply = await self.call("command", {"roverId": self.rover, "type": kind, "data": data or {}})
        if reply.get("ignored"):
            raise RuntimeError(str(reply.get("reason") or "ignored"))
        return str(reply.get("id") or "")

    async def drive(self, left, right):
        """Fire and forget: wheel commands repeat at 10 Hz and must not queue up."""
        if self.connected and self.rover:
            if self.rec:
                self.rec.changes("wheels", {"left": left, "right": right})

            def rejected(reply=None):
                if (left or right) and isinstance(reply, dict) and reply.get("error"):
                    self.drive_error = str(reply["error"])[:120]
            await self.sio.emit("command", {"roverId": self.rover, "type": "drive",
                                            "data": {"driveDirect": {"left": left, "right": right}}}, callback=rejected)

    # ---- camera ------------------------------------------------------------
    def set_frame(self, jpeg):
        self.frame, self.frame_at = jpeg, time.monotonic()
        self.frame_seq += 1

    async def camera(self, rid):
        """Keep the picture coming: WebRTC first, server snapshots as fallback."""
        while self.connected and self.rover == rid:
            try:
                if self.settings["video_mode"] != "snapshots":
                    try:
                        await self._whep(rid)
                    except Exception as e:
                        self.event("camera", text=f"Video stream failed ({(str(e) or type(e).__name__)[:100]}); using snapshots")
                await self._snapshots(rid, 12)
            except Exception as e:
                if self.connected:
                    self.event("camera", text=(str(e) or type(e).__name__)[:160])
            await asyncio.sleep(2)

    async def _snapshots(self, rid, seconds):
        self.media, self._snap_ts = "snapshots", 0
        reply = await self.call("roverSnapshot:subscribe", {"ids": [rid]})
        if rid not in [str(x) for x in reply.get("subscribed", [])]:
            raise RuntimeError("Camera snapshots not allowed")
        end = time.monotonic() + (seconds if self.settings["video_mode"] != "snapshots" else 1e9)
        try:
            while self.connected and self.rover == rid and time.monotonic() < end:
                await asyncio.sleep(.5)
        finally:
            with contextlib.suppress(Exception):
                await self.sio.emit("roverSnapshot:unsubscribe", {"ids": [rid]})

    async def _whep(self, rid):
        base = self.settings["mrr_url"]
        grant = await self.call("video:request", {"roverId": rid})
        url = urljoin(base + "/", grant["url"])
        if urlsplit(url).netloc != urlsplit(base).netloc:
            raise ValueError("Video URL points at another server")
        auth = aiohttp.BasicAuth(grant["token"], grant["token"])
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(urls="stun:stun.l.google.com:19302")]))
        resource, readers = None, []

        async def consume(track):
            last = 0
            while True:
                frame = await track.recv()
                if time.monotonic() - last < .06:
                    continue
                last = time.monotonic()
                jpeg = await asyncio.to_thread(lambda: shrink(frame.to_image()))
                if self.rover == rid and self.media == "webrtc":
                    self.set_frame(jpeg)

        @pc.on("track")
        def on_track(track):
            if track.kind == "video":
                readers.append(asyncio.create_task(consume(track)))

        try:
            pc.addTransceiver("video", direction="recvonly")
            await asyncio.wait_for(pc.setLocalDescription(await pc.createOffer()), 12)
            async with self.http.post(url, data=pc.localDescription.sdp, auth=auth, allow_redirects=False,
                                      headers={"Content-Type": "application/sdp"},
                                      timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status not in (200, 201):
                    raise RuntimeError(f"HTTP {r.status}")
                if r.headers.get("Location"):
                    resource = urljoin(url, r.headers["Location"])
                    if urlsplit(resource).netloc != urlsplit(url).netloc:
                        resource = None
                answer = await r.text()
            self.media = "webrtc"
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
            began = time.monotonic()
            while self.rover == rid and self.connected:
                now = time.monotonic()
                for t in readers:
                    if t.done():
                        raise RuntimeError("stream ended: " + repr(t.exception()))
                if pc.connectionState in ("failed", "closed"):
                    raise RuntimeError("stream " + pc.connectionState)
                if now - max(began + 6, self.frame_at) > 4:
                    raise RuntimeError("no pictures")
                await asyncio.sleep(.25)
        finally:
            for t in readers:
                t.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            await pc.close()
            if resource:
                with contextlib.suppress(Exception):
                    async with self.http.delete(resource, auth=auth, timeout=aiohttp.ClientTimeout(total=3)):
                        pass
