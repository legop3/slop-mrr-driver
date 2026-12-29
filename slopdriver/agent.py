"""The driving loop: look, ask the model, do exactly what it said, tell it what happened."""
import asyncio
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import pathlib
import random
import re
import time
from collections import Counter, deque

from PIL import Image, ImageDraw, ImageStat

from . import brain, photos
from .finds import Finds
from .geometry import Lens, detail, footprint, floor_scores, lens_scores, likeness, own_body, settled, upright_edges
from .llm import LLM, partial
from .mrr import MRR
from .pilot import Move, Pilot
from .recorder import Recorder
from .revisit import Views, common, features
from .store import FREE_ROAM, validate
from .world import LIGHTS, VAGUE, Contacts, Near, Odometry, Place, angle_words, colour_name

log = logging.getLogger("agent")
PUSH = .5                    # metres to shove something
CLEAR = .25                  # metres from the middle of the rover to a thing it stops for
CALLS = {brain.EYES: "look", brain.TELL_SYSTEM: "tell", brain.PARTS_SYSTEM: "check what it did", brain.SYSTEM: "decide", brain.LOOK_UP: "look up", brain.GOAL_SYSTEM: "think up goals", brain.CHOOSE_SYSTEM: "choose a goal",
         brain.NAMING: "choose a name", brain.CHAT_SYSTEM: "chat", brain.REQUEST: "read a chat message"}
DARK = 30                    # brightness (0..255) of a picture below which it needs its own headlight
CAMERA_AHEAD = .14          # metres from the middle of the rover to its camera
COMMON = set("find near next stop drive beside with that this then from your look goto where there back into over what please until them they have right left".split())


class Agent:
    def __init__(self, store, http, data_dir):
        self.store, self.http = store, http
        self.events = deque(maxlen=120)
        self.rec = Recorder(pathlib.Path(data_dir) / "recordings", float(os.getenv("RECORD_GB", "10")))
        self.llm = LLM(data_dir, store.settings["model"])
        self.llm.http, self.llm.rec = http, self.rec
        self.mrr = MRR(store.settings, store.identity, http, self.event)
        self.mrr.rec = self.rec
        self.odo, self.contacts, self.place, self.near = Odometry(), Contacts(), Place(), Near()
        self.pilot = Pilot(self.odo, self.contacts, self.place, self.mrr.drive, self.mrr.blocked)
        self.pilot.near = self._near
        self.mrr.on_sensors = self._sensors
        self.mrr.on_permission_lost = self._permission_lost
        self.phase, self.problem = "starting", ""
        self.history = deque(maxlen=10)
        self.effort = Counter()               # since the mission began: actions, and what got in the way
        self.decision, self.decisions, self.ai_text = None, 0, ""
        self.shown, self.pictures = {"id": 0, "taken": 0, "marks": [], "dot": None, "ahead": True}, deque(maxlen=5)
        self.doing = None                     # the action being carried out, or the last one, and the picture it came from
        self.lens = Lens()
        self.views, self.fixes = Views(CAMERA_AHEAD), deque(maxlen=200)     # places it knows by sight; (degrees, metres) the wheels were off
        self.sight = None                     # for the dashboard: what the camera made of its position in the last picture
        self.lens_turns = deque(maxlen=12)
        self.chat_read, self.last_said, self.said = 0, time.monotonic(), deque(maxlen=12)
        self.last_photo = -99
        self.sights = deque(maxlen=60)        # what it reported seeing, for finding a name
        self.request_read, self.mission_since = 0, time.monotonic()
        self.goal_after, self.used = 0, {}
        self.reached = None                   # it drove up to what the mission needs: name, where it stopped, the picture it saw it in
        self.name_from = 15
        self.lens_locked, self.lens_tries = False, 0
        self.floor_drives, self.floor_locked, self.floor_from = deque(maxlen=40), False, None
        self.body, self.body_views, self.body_from = None, [], None       # outline of its own bars in the picture
        self.hints, self.hint_from, self.hint_read = deque(maxlen=4), {}, 0
        self.talking_until = self.busy_since = 0
        self.still = None                     # the picture the current move is compared with
        self.left_dock_at, self.lit_at = None, -9999
        self.lamp_at, self.lamp_rest, self.dim = 0, 30, 0      # when to look if it still needs its headlight, how long that lasts, dark pictures in a row
        self._bright, self.saw_robot = (-1, 255), False
        self.levelled, self.laser_on, self.last_laser, self.last_up = False, False, -999, -999
        self.tally = Counter(forward=0, bumps=0, refused=0)
        self.seconds = deque(maxlen=50)
        self.view = None                      # the picture it is deciding on
        self._remember()
        self.taken = deque(maxlen=4)          # the photos it meant to take, not the ones that went along with chat
        self.epoch = 0                        # bumped whenever pending decisions become void
        self.tasks, self.camera_task = [], None

    @property
    def cfg(self):
        return self.store.settings

    def event(self, kind, **body):
        self.events.append({"ts": time.time(), "kind": kind, **body})
        self.store.log(kind, body)
        self.rec.write("event", what=kind, **body)
        log.info("%s %s", kind, json.dumps(body, ensure_ascii=False, default=str)[:400])

    def _sensors(self, s):
        self.odo.update(s)
        self.contacts.update(s, self.odo.travelled)
        if not self.mrr.docked():
            self.place.floor.drive(self.odo.pose)
            for side, v in self.near.update(s).items():
                self.place.floor.feel(self.odo.pose, side, .06 if v < 400 else .02, "sensed")
        self.place.step(self.odo.pose)
        self.rec.changes("sensors", s, pose=[round(v, 3) for v in self.odo.pose])

    def _near(self):
        front = [self.mrr.sensors.get(k) for side, k in LIGHTS if side.startswith("front")]
        return any(type(v) in (int, float) and v > 250 for v in front)

    async def _permission_lost(self):
        self.levelled = False
        if self.pilot.moving:
            await self.pilot.halt("stopped: not your turn to drive")

    # ---- lifecycle ---------------------------------------------------------
    def start(self):
        code = hashlib.sha1(b"".join(f.read_bytes() for f in sorted(pathlib.Path(__file__).parent.glob("*.*")))).hexdigest()[:10]
        self.rec.write("start", code=code, settings={k: v for k, v in self.store.public().items() if k != "cookie_user_id"})
        self.apply_settings()
        self.tasks = [asyncio.create_task(t) for t in (self.llm.run(), self.pilot.run(), self._connection(), self._drive(), self._learn_floor(), self._watch_motion(), self._record_camera())]

    async def stop(self):
        with contextlib.suppress(Exception):
            await self.void("driver shut down")
            await self._leave()
        for t in self.tasks + ([self.camera_task] if self.camera_task else []):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.rec.close()

    async def _watch_motion(self):
        """Wheels can turn without getting anywhere, which no other sensor notices. The camera does."""
        while True:
            await asyncio.sleep(.1)
            with contextlib.suppress(OSError):
                await self._check_motion()

    async def _check_motion(self):
        m, move = self.mrr, self.pilot.move
        if not move or not m.frame or self.dark:
            self.still = None
            return
        seq, jpeg, pose = m.frame_seq, m.frame, self.odo.at(m.frame_at - .15)
        s = self.still
        if not s or s["move"] is not move:
            self.still = {"move": move, "pose": pose, "seq": seq, "view": await asyncio.to_thread(detail, jpeg), "trail": len(self.place.trail)}
            return
        # How far it should have come since the picture it compares with, 1 = far enough to look different.
        far = max(math.dist(pose[:2], s["pose"][:2]) / .09, abs(math.degrees(pose[2] - s["pose"][2])) / 11)
        if seq < s["seq"] + 2 or far < 1:
            return
        view = await asyncio.to_thread(detail, jpeg)
        if likeness(s["view"], view) < .9:
            self.still = {**s, "pose": pose, "seq": seq, "view": view, "trail": len(self.place.trail)}
        elif far >= 2 and self.pilot.move is move and abs(s["view"] - view).max() > 0:       # exactly equal is a frozen video
            self.still = None
            await self.pilot.stuck(s["pose"])
            self.place.untrail(s["pose"], s["trail"])

    def _recognise(self, jpeg):
        """Which places it pictured before are in this picture. Needs to know the lens and the bars of this very rover."""
        if not self.lens_locked or self.body is None or self.views.jpeg == jpeg:
            return None
        self.views.jpeg = jpeg
        view = features(jpeg, self.body)
        return view and (view, self.views.find(view, self.lens))

    async def _sight(self, jpeg, shown, small):
        """_recognise, and what the dashboard shows of it: the best match, and the points it rests on."""
        known = len(self.views.kept)
        sight = await asyncio.to_thread(self._recognise, jpeg)
        note = shown["id"], time.monotonic(), await asyncio.to_thread(resize, small, 480)
        report = {"id": shown["id"], "known": known, "matches": 0}
        if not sight:
            report["why"] = "camera not measured yet" if not self.lens_locked or self.body is None else "too little to see in this picture"
        elif sight[1]:
            old, votes, yaw, _, _ = max(sight[1], key=lambda f: f[1])
            points = await asyncio.to_thread(common, old[0], sight[0], self.lens)
            report.update(matches=len(sight[1]), votes=votes, points=points, heading=old[3] + yaw, at=[round(v, 3) for v in old[1:4]])
            if old[6]:
                report.update(old=old[6][0], age=round(time.monotonic() - old[6][1]))
        if self.shown is shown:
            self.sight = report
        return sight, note

    def _locate(self, sight, pose, note=None):
        """Put the rover where the camera shows it is, when the wheels have it wrong."""
        if not sight:
            self.place.floor.settle()
            return pose
        view, found = sight
        there = self.views.settle(view, pose, found, note)
        self.place.floor.settle(pose, there)
        if found:
            off = math.degrees(there[2] - pose[2]), math.dist(there[:2], pose[:2])
            self.odo.shift(pose, there)
            self.fixes.append((round(off[0]), round(off[1], 2)))
            if self.sight and note and self.sight["id"] == note[0]:
                trusted = abs(math.remainder(self.sight.pop("heading") - there[2], 2 * math.pi)) < math.radians(12)
                self.sight = {**self.sight, "off": self.fixes[-1], "trusted": trusted, "wheels": [round(v, 3) for v in pose], "camera": [round(v, 3) for v in there]}
            self.rec.write("place", wheels=pose, camera=there, found=[[m[1], *(round(v, 3) for v in m[2:])] for m in found])
        return there

    async def _record_camera(self):
        """What happened between the pictures the model looked at: one small picture a second while moving."""
        seq = 0
        while True:
            await asyncio.sleep(1)
            m = self.mrr
            self.rec.changes("phase", {"phase": self.phase, "problem": self.problem})
            if m.frame and m.frame_seq != seq and self.pilot.moving:
                seq = m.frame_seq
                with contextlib.suppress(OSError):
                    small = await asyncio.to_thread(resize, m.frame, 480)
                    self.rec.write("camera", picture=self.rec.picture(small), pose=[round(v, 3) for v in self.odo.pose])

    def _remember(self):
        """Take up what it knows of this server."""
        s = self.store
        self.mrr.identity = s.identity
        self.purpose = json.loads(s.get("purpose") or "null")       # the overall goal it chose
        self.finds, self.album = Finds(s.db, s.folder / "finds"), photos.Album(s.db, s.folder / "photos")

    async def change_settings(self, changes):
        """Returns what changed. Another server is another building: nothing it has in mind goes along."""
        new, here = validate(changes, self.cfg), self.store.folder
        if any(new[k] != self.cfg[k] for k in ("mrr_url", "nickname", "cookie_user_id", "admin_token")):
            await self.void("settings changed")
            await self._leave()
        changed = self.store.save(changes)
        if "nickname" in changed and "own_name" not in changed:
            self.store.save({"own_name": False})            # a name typed in by hand stays
        if self.store.folder != here:
            self.epoch += 1
            self._remember()
            self._new_place()
            self.mrr._clear()
            self.mrr.unfit.clear()
            for seen in (self.sights, self.said, self.taken, self.hints, self.hint_from, self.effort, self.tally, self.used, self.pictures, self.events):
                seen.clear()
            self.tally.update(forward=0, bumps=0, refused=0)
            self.decision, self.doing, self.ai_text, self.saw_robot = None, None, "", False
            self.chat_read = self.request_read = self.hint_read = self.mrr.chat_seq
            self.goal_after, self.talking_until, self.mission_since = 0, 0, time.monotonic()
            self.name_from = self.decisions + 15
            self.rec.write("server", url=self.cfg["mrr_url"])
            self.event("connection", text="Now at " + self.store.folder.name + (", for the first time" if not self.finds.items and not self.store.facts() else ""))
        self.apply_settings()
        return changed

    def apply_settings(self):
        c = self.cfg
        self.mrr.settings = c
        self.odo.wheel_base = c["wheel_base_mm"] / 1000
        self.llm.use(c["model"])

    def new_mission(self, text, giver=""):
        """Start, replace or (empty text) end the mission, and drop what belonged to the old one."""
        self.store.put("mission_by", giver if text.strip() else "")
        self.mission_since, self.hint_read = time.monotonic(), self.mrr.chat_seq
        self.store.save({"mission_goal": text.strip()[:400]})
        self.hints.clear()
        self.hint_from = {}
        self.history.clear()
        self.effort.clear()
        self.place.landmarks.pop(brain.GOAL, None)
        self.reached = None
        self.epoch += 1

    @property
    def giver(self):
        """Who in chat gave the current mission; empty for the operator."""
        return self.store.get("mission_by") or ""

    async def _take_requests(self):
        """Let people in chat give, change and cancel missions. The operator's own mission stands."""
        mission = self.cfg["mission_goal"]
        if mission and self.giver and time.monotonic() - self.mission_since > 600:
            self.event("mission", text="Gave up after ten minutes: " + mission)
            self.new_mission("")
            await self._say("I give up on that one: " + mission, True)
            return
        called = re.compile(r"\b(slop|slop ?driver|" + re.escape(self.cfg["nickname"]) + r")\b", re.I)
        fresh = [m for m in self.mrr.chat if m["seq"] > self.request_read and not m["mine"] and not m.get("bot")]
        self.request_read = self.mrr.chat_seq
        fresh = [m for m in fresh if called.search(m["text"]) and "http" not in m["text"]]
        if not fresh or not (self.cfg["chat_missions"] or self.cfg["own_name"] or self.cfg["own_goals"]):
            return
        m = fresh[-1]
        d = json.loads(await self.llm.see(brain.REQUEST, brain.request(m["name"], m["text"], mission, self.cfg["nickname"]), [], brain.REQUEST_SCHEMA, 170, .1))
        if d["kind"] == "rename":
            await self._choose_name(f"{m['name']} said: {m['text']}")
            return
        if d["kind"] == "goal":
            if self.cfg["own_goals"] and not mission and time.time() - (self.purpose or {}).get("since", 0) > 120:
                self.end_goal()
                await self._maybe_choose_goal(f"{m['name']} said: {m['text'][:200]}")
            return
        if not self.cfg["chat_missions"] or mission and not self.giver:
            return
        if d["kind"] == "mission" and len(d["mission"].strip()) > 5:
            self.new_mission(d["mission"], m["name"])
        elif d["kind"] == "cancel" and mission:
            self.new_mission("")
        else:
            return
        self.event("mission", text=self.cfg["mission_goal"] or "cancelled", by=m["name"])
        self.chat_read = self.mrr.chat_seq
        await self._say(d["say"] or "ok", True)

    # ---- its own goal ------------------------------------------------------
    def end_goal(self):
        if self.purpose:
            past = json.loads(self.store.get("past_goals") or "[]")
            self.store.put("past_goals", json.dumps((past + [self.purpose["goal"]])[-12:]))
        self.purpose, self.goal_after = None, 0
        self.store.put("purpose", "null")

    def _deed(self, text):
        """Something that may count toward its overall goal."""
        if self.purpose and not self.cfg["mission_goal"]:
            self.purpose["deeds"] = (self.purpose.get("deeds", []) + [text[:160]])[-12:]
            self.purpose["news"] = self.purpose.get("news", 0) + 1
            self.store.put("purpose", json.dumps(self.purpose))

    async def _review_goal(self):
        """Now and then it looks back at its overall goal and says whether it is reached. Mid-drive it never thinks of that."""
        p = self.purpose
        if not p or not self.cfg["own_goals"] or self.cfg["mission_goal"] or self.cfg["run_mode"] != "drive":
            return
        idle = time.time() - max(p["since"], p.get("reviewed", 0))
        if idle < 300 or idle < 1200 and not p.get("news"):
            return
        self.phase = "Reviewing its goal"
        minutes = round((time.time() - p["since"]) / 60)
        text = brain.progress(p["goal"], p.get("done_when", ""), minutes, p.get("deeds", []), list(dict.fromkeys(self.sights))[-1:-40:-5])
        d = json.loads(await self.llm.see(brain.REVIEW_SYSTEM, text, [], brain.review_schema(minutes), 250, .2))
        if p is not self.purpose:
            return
        self.event("goal_review", text=p["goal"], **{k: d[k] for k in ("achieved", "missing", "verdict")})
        if d["verdict"] == "carry on":
            p["reviewed"], p["news"] = time.time(), 0
            self.store.put("purpose", json.dumps(p))
        else:
            self.end_goal()
            await self._say(d["say"], True)

    async def _maybe_choose_goal(self, wish=""):
        """What it wants to do with itself. How is up to the driving decisions."""
        if (not self.cfg["own_goals"] or self.purpose or self.cfg["mission_goal"] or self.cfg["run_mode"] != "drive"
                or time.monotonic() < self.goal_after or len(self.sights) < 12 and not wish):
            return                                      # before it has seen the place it only makes things up
        self.goal_after = time.monotonic() + 60         # when nothing comes of it, drive on first
        self.phase = "Choosing a goal"
        chat = [f"{m['name']}: {m['text'][:90]}" for m in self.mrr.chat if not m["mine"] and not m.get("bot") and "http" not in m["text"]][-6:]
        text = brain.reflect(self.cfg["nickname"], notes=self.store.facts(8), robots=self._robots(),
                             seen=list(dict.fromkeys(self.sights))[-1:-40:-5], chat=chat, wish=wish)
        epoch = self.epoch
        ideas = json.loads(await self.llm.see(brain.GOAL_SYSTEM, text, [], brain.GOAL_SCHEMA, 330, .9))["ideas"]
        past = json.loads(self.store.get("past_goals") or "[]")     # shown to it, these only get copied
        ideas = [i for i in ideas if i["goal"] not in past] or ideas
        listed = "\n".join(f"{n}. {i['goal']}" for n, i in enumerate(ideas, 1))
        d = json.loads(await self.llm.see(brain.CHOOSE_SYSTEM, text + "\nYour ideas:\n" + listed + ("\nChoose idea 1 unless it is unkind." if wish else ""), [], brain.choose_schema(len(ideas)), 330, .3))
        if epoch != self.epoch:
            return
        self.purpose = {"goal": ideas[max(1, min(len(ideas), d["choice"])) - 1]["goal"], "why": d["why"], "done_when": d["done_when"], "since": time.time(), "deeds": []}
        self.store.put("purpose", json.dumps(self.purpose))
        self.event("goal", text=self.purpose["goal"], why=d["why"], ideas=[i["goal"] for i in ideas])
        await self._say(d["say"], True)

    async def _maybe_choose_name(self):
        """A first name of its own once it has seen something of the place, then a rethink now and then."""
        since = time.time() - float(self.store.get("named_at") or 0)
        if self.cfg["own_name"] and self.decisions >= self.name_from and since > 6 * 3600:
            self.name_from = self.decisions + 20         # when nothing comes of it, try again later
            await self._choose_name()

    async def _choose_name(self, wish=""):
        if not self.cfg["own_name"] or wish and time.time() - float(self.store.get("named_at") or 0) < 300:
            return
        now = self.cfg["nickname"]
        used = json.loads(self.store.get("old_names") or "[]")
        people = [str(u.get("nickname") or "") for u in (self.mrr.session or {}).get("users") or [] if isinstance(u, dict)]
        taken = sorted({n for n in people + [str(r.get("name") or r.get("id")) for r in self.mrr.roster] if n and n != now})
        seen = list(dict.fromkeys(self.sights))
        chat = [f"{c['name']}: {c['text'][:80]}" for c in self._chat()]
        d = json.loads(await self.llm.see(brain.NAMING, brain.naming(now, taken[:30], used, seen[-1:-60:-6], chat, wish), [],
                                          brain.NAMING_SCHEMA, 190, .9))
        name = " ".join(d["name"].split())
        same = {n.casefold() for n in taken + used + [now]}
        if not re.fullmatch(r"[^\W\d_][\w '\-]{1,19}", name) or name.casefold() in same:
            self.event("name", text=f"Did not take the name {name!r}")
            return
        try:
            name = await self.mrr.rename(name)
        except Exception as e:
            self.event("error", text="Name change refused: " + str(e)[:120])
            return
        self.store.save({"nickname": name})
        self.store.put("old_names", json.dumps((used + [now])[-12:]))
        self.store.put("named_at", str(time.time()))
        self.event("name", text=f"Now called {name}", idea=d["idea"])
        await self._say(d["say"] if name.casefold() in d["say"].casefold() else f"I'm {name} now", True)

    def _heard(self):
        """Keep what people say about the mission until it ends; chat scrolls away."""
        words = {w for w in re.findall(r"\w{4,}", self.cfg["mission_goal"].casefold())} - COMMON
        for m in self.mrr.chat:
            if m["mine"] or m.get("bot") or m["seq"] <= self.hint_read:
                continue
            self.hint_read, now, text = m["seq"], time.monotonic(), m["text"]
            if not self.cfg["mission_goal"] or "http" in text or len(text) > 160 or text.rstrip().endswith("?"):
                continue
            said = set(re.findall(r"\w{4,}", text.casefold()))
            # "its a plushie" right after "the fish is by the speakers" is about the fish too.
            if said & words or self._names().search(text) or now - self.hint_from.get(m["name"], -99) < 30:
                self.hint_from[m["name"]] = now
                self.hints.append(f"{m['name']}: {text}")

    async def void(self, reason):
        """Drop whatever is being decided or done."""
        self.epoch += 1
        await self.pilot.halt(reason)
        await self._cancel_docking()
        await self._laser_off()

    async def _laser_off(self):
        if self.laser_on and self.mrr.permitted():
            self.laser_on = False
            with contextlib.suppress(Exception):
                await self.mrr.command("laser", {"laser": {"action": "off"}})

    async def _tilt(self, up=False):
        """Level camera for driving, or tilted up for a look. Distances only hold when it is level."""
        servo = self.mrr.info.get("cameraServo") or {}
        level = servo.get("homeAngle") or 0
        angle = min(servo.get("maxAngle") or 0, level + (45 if (servo.get("maxAngle") or 0) > 60 else 25)) if up else level
        await self.mrr.command("servo", {"servo": {"angle": angle}})
        await asyncio.sleep(.5)
        await self._settle(time.monotonic())

    async def _level_camera(self):
        """Whoever drove before may have left the camera tilted."""
        if not self.levelled:
            self.levelled = True
            if (self.mrr.info.get("cameraServo") or {}).get("enabled"):
                await self._tilt()

    async def _make_light(self):
        """In the dark, switch on the room lights. The model never got round to it."""
        m = self.mrr
        if not self.dark:
            return
        # Whoever switches them off again wants it dark, so that is left alone for a while.
        off = m.lights_off() if self.cfg["room_lights"] and time.monotonic() - self.lit_at > 1800 else []
        if off:
            self.phase, self.lit_at = "Switching on the lights", time.monotonic()
            failed = [r for r in await asyncio.gather(*(m.light_on(e) for e in off), return_exceptions=True) if isinstance(r, Exception)]
            if failed:
                self.event("error", text=f"{len(failed)} of {len(off)} lights did not switch on: {str(failed[0])[:100]}")
            if len(failed) < len(off):
                self.event("lights", text="It was dark, switched on the room lights")
            await asyncio.sleep(2)                      # until the lamps and the camera have adjusted
            await self._settle(time.monotonic())

    async def _headlight(self):
        """On when it is really dark, off as soon as it is not: it glares, for people and in the picture."""
        m, now = self.mrr, time.monotonic()
        if not (m.info.get("headlight") or {}).get("enabled"):
            return
        if m.state.get("headlightOn"):
            if now < self.lamp_at and not m.docked():
                return
            # With it on every picture is bright, so the only way to find out is to switch it off for a moment.
            self.phase = "Checking if it still needs its headlight"
            if not await self._lamp(False):
                return
            if not m.docked():
                await asyncio.sleep(2)                  # until the camera has adjusted
                await self._settle(time.monotonic())
                if self.brightness < DARK:
                    self.lamp_rest = min(300, self.lamp_rest * 2)
                    await self._lamp(True)
                    return
            self.dim, self.lamp_rest = 0, 30
            self.event("lights", text="Headlight off, " + ("back on the dock" if m.docked() else "there is light enough"))
            return
        # One dark picture may be just the underside of a couch.
        self.dim = self.dim + 1 if self.brightness < DARK and not m.docked() else 0
        if self.dim >= 2 and now > self.lamp_at and await self._lamp(True):
            self.event("lights", text="It is dark, headlight on")

    async def _lamp(self, on):
        """Switch its headlight. It is looked at again after lamp_rest seconds."""
        try:
            await self.mrr.command("headlight", {"headlight": {"action": "on" if on else "off"}})
        except Exception as e:                          # drive on as it is
            self.lamp_at = time.monotonic() + 120
            self.event("error", text="Headlight: " + str(e)[:100])
            return False
        self.lamp_at = time.monotonic() + (self.lamp_rest if on else 0)
        await asyncio.sleep(.5)
        if on:
            await self._settle(time.monotonic())
        return True

    async def _lamp_off(self):
        """Before it leaves a rover."""
        if self.mrr.permitted() and self.mrr.state.get("headlightOn"):
            with contextlib.suppress(Exception):
                await self.mrr.command("headlight", {"headlight": {"action": "off"}})

    async def _leave(self):
        await self._lamp_off()
        await self.mrr.disconnect()

    async def choose_rover(self, rid):
        """Ask the server for this rover, as a person does by clicking it in MRR. Raises if that can't be."""
        m = self.mrr
        if not m.connected or not m.session:
            raise ValueError("Not connected to MRR. Press Drive first.")
        rover = next((r for r in self.rovers() if r["id"] == rid), None)
        if not rover:
            raise ValueError("There is no such rover")
        if rover["here"]:
            return
        if rover["no"]:
            raise ValueError(f"{rover['name']}: {rover['no']}")
        if m.rover:
            await self.void("another rover was chosen")
            await self._lamp_off()
        try:
            await m.request_rover(rid)
        except RuntimeError as e:
            raise ValueError(f"MRR said no: {e}" + (f". {m.closed()}." if m.closed() else "")) from e
        self.event("rover", text=f"Asked for {rover['name']}")
        await m.sio.emit("session:resync")

    def rovers(self):
        """The rovers to choose from: who is on them, and why one can't be had. note: what may stand in the way.

        Who gets a locked or private one is up to the server: admins do, and people who were given access.
        """
        m, s, out = self.mrr, self.mrr.session or {}, []
        for r in m.roster:
            rid, private = str(r.get("id")), r.get("private") or {}
            no = "" if m.roomba(rid) else "not a Roomba, so it lacks the sensors to drive by"
            note = ("private and closed" if private.get("enabled") and not private.get("open")
                  else "locked" + (": " + str(r["lockReason"])[:80] if r.get("lockReason") else "") if r.get("locked")
                  else f"MRR wants {m.info.get('name') or 'the rover it has'} docked and charging first" if s.get("canLeaveRover") is False else "")
            queue = [q for q in (r.get("turn") or {}).get("queue") or () if isinstance(q, dict) and q.get("socketId") != s.get("socketId")]
            out.append({"id": rid, "name": r.get("name") or rid, "colour": r.get("color") or "", "about": str(r.get("description") or "")[:120], "no": no, "note": note, "here": rid == m.rover,
                        "docked": (r.get("docking") or {}).get("phase") in ("charging", "docked"), "battery": (r.get("batteryState") or {}).get("percentDisplay"),
                        "people": [str(q.get("name") or "somebody")[:24] for q in queue]})
        return out

    async def _cancel_docking(self):
        """Homing runs on the rover itself and carries on by itself until told to stop.

        A homing Roomba ignores cancelDocking, which only sets the wheels to
        zero. undock takes back control and, off the dock, moves nothing.
        """
        kind = {"seeking": "undock", "assisting": "cancelDocking"}.get(self.mrr.dock.get("phase"))
        if kind and self.mrr.permitted():
            with contextlib.suppress(Exception):
                await self.mrr.command(kind)

    async def _connection(self):
        """Connect, take the rover the server assigns, keep the camera running."""
        delay, retry_at, asked_at, dropped_at = 2, 0, 0, 0
        while True:
            await asyncio.sleep(.5)
            now = time.monotonic()
            try:
                if not self.cfg["auto_connect"] or not self.cfg["mrr_url"] or self.cfg["run_mode"] == "paused":
                    if self.mrr.connected:
                        await self.void("disconnected")
                        await self._leave()
                    continue
                if not self.mrr.connected:
                    if now < retry_at:
                        continue
                    self.mrr.rover = None
                    await self.void("connection lost")
                    retry_at, delay = now + delay, min(60, delay * 2)
                    await self.mrr.connect()
                    self.lit_at = -9999         # MRR switches them off by itself when nobody drives
                    delay = 2
                    continue
                if self.mrr.session is None:
                    continue
                given = self.mrr.assigned
                if given != self.mrr.rover:
                    await self._attach(given)
                self.mrr.check_senses()
                if self.mrr.wants_another() and now - asked_at > 6:
                    pick = next(iter(self.mrr.candidates()), None)
                    if pick:
                        asked_at = now
                        await self.mrr.request_rover(str(pick["id"]))
                        await self.mrr.sio.emit("session:resync")
                # Whoever is taken off a rover, for being idle say, is not queued for another. Joining again is.
                dropped_at = (dropped_at or now) if self.mrr.left_out() else 0
                if dropped_at and now - dropped_at > 60:
                    dropped_at = 0
                    self.event("rover", text="Taken off the rover and not in the queue, joining again")
                    await self.mrr.disconnect()
                self.problem = ""
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.problem = (str(e) or type(e).__name__)[:200]

    async def _attach(self, rid):
        await self.void("rover changed")
        if self.camera_task:
            self.camera_task.cancel()
            await asyncio.gather(self.camera_task, return_exceptions=True)
            self.camera_task = None
        self.mrr._forget_rover()
        self.mrr.rover, self.levelled = rid, False
        self._new_place()
        if rid:
            saved = self._saved_lens(rid)
            self.body, self.body_views, self.body_from = json.loads(self.store.get("body:" + rid) or "null"), [], None
            self.lens_turns.clear()
            self.lens_locked = bool(saved and saved[2:])
            floor = json.loads(self.store.get("floor:" + rid) or "null")
            self.floor_drives.clear()
            self.floor_locked, self.floor_from = bool(floor), None
            cm, tilt = floor or (10, 0)
            self.lens = Lens(*(saved or (110, "pinhole"))[:2], cm / 100, tilt)
            self.camera_task = asyncio.create_task(self.mrr.camera(rid))
            self.event("rover", text=f"Driving {self.mrr.info.get('name') or rid}")

    def _built(self, rid):
        """Nothing names the camera, but rovers built alike have the same tilt hardware. "" if unknown."""
        servo = next((r for r in self.mrr.roster if str(r.get("id")) == rid), {}).get("cameraServo") or {}
        built = [servo.get(k) for k in ("pin", "minPulseUs", "maxPulseUs", "minAngle", "maxAngle")]
        return json.dumps(built) if servo.get("enabled") and None not in built else ""

    def _saved_lens(self, rid):
        """Its measured lens, or that of a rover with the same camera.

        A new rover then sees right from the start, without measuring first.
        """
        built = self._built(rid)
        shared = built and "camera:" + built
        mine = json.loads(self.store.get("lens:" + rid) or "null")
        if mine and mine[2:]:
            if shared and not self.store.get(shared):
                self.store.put(shared, json.dumps(mine))
            return mine
        return json.loads(shared and self.store.get(shared) or "null") or mine

    def _new_place(self):
        self.odo.reset()
        self.contacts.__init__()
        self.near.__init__()
        self.place.clear()
        self.views.clear()                  # another rover, another camera, another starting point
        self.fixes.clear()
        self.sight = None
        self.lamp_at, self.lamp_rest, self.dim = 0, 30, 0
        self.reached = None
        self.history.clear()

    # ---- what the model gets ----------------------------------------------
    def actions(self):
        """Only things that are physically possible right now."""
        m = self.mrr
        if m.docked() or m.state.get("drivingMode") is False:
            b = m.battery()
            if b["low"] or b["critical"]:
                return ["wait"]
            return ["undock", "wait"] + (["done"] if self.cfg["mission_goal"] else [])
        b = m.battery()
        # Homing often fails, so after a try the wheels are free again to get closer.
        tried = bool(self.history) and self.history[-1]["did"] == "dock"
        if b["critical"] and not tried:
            return ["dock"]
        acts = []
        if not self.contacts.bump and not self.contacts.cliff:
            acts += ["approach", "go"]
        last = [h["did"].split()[0] for h in self.history]
        # Straight after backing off a bump, turn before driving again.
        results = [h["result"] for h in self.history]
        if len(last) > 1 and last[-1] == "back_up" and "bumped" in results[-2]:
            acts = [a for a in acts if a not in ("approach", "go")]
        elif results and "Nothing ahead has room" in results[-1]:
            acts = [a for a in acts if a not in ("go", "approach")]       # only a turn or backing up changes that
        # Two turns in a row have shown it all there is to see from one spot.
        # A third is where it starts to spin in circles, so then it drives, if it can.
        if "go" not in acts or not (len(last) > 1 and all(a in ("turn_left", "turn_right", "turn_to:") for a in last[-2:])):
            acts += ["turn_left", "turn_right"]
        acts.append("back_up")
        acts.append("wait")
        asked = self.cfg["mission_goal"] + " ".join(c["text"] for c in self.mrr.chat if not c["mine"] and not c.get("bot") and c["seq"] > max(0, self.mrr.chat_seq - 4))
        if not tried and (b["low"] or b["critical"] or "dock" in asked.lower()):
            acts.append("dock")
        # Extras are offered when they make sense, so that they don't become a habit.
        now, asked = time.monotonic(), asked.lower()
        if "approach" in acts and last[-2:] != ["push:"] * 2 and last[-1:] != ["push:"]:
            acts.append("push")
        if (m.info.get("cameraServo") or {}).get("enabled") and last[-1:] != ["look_up"] and (now - self.last_up > 180 or "up" in asked.split() or self._there() and self.last_up < self.reached["at"]):
            acts.append("look_up")
        if (m.info.get("headlight") or {}).get("enabled") and last[-1:] != ["headlight"] and "light" in asked:
            acts.append("headlight")
        if (m.info.get("laser") or {}).get("enabled") and last[-1:] != ["laser"] and (now - self.last_laser > 300 or "laser" in asked):
            acts.append("laser")
        for act, rest in self._tools().items():
            if last[-1:] not in ([act], [act + ":"]) and now - self.used.get(act, -9999) > rest:
                acts.append(act)
        # After a rejected "done" it has to do something first.
        if self.cfg["mission_goal"] and not (last and last[-1] == "done"):
            acts.append("done")
        return acts

    def _tools(self):
        """Extras this rover and server have, and how many seconds each rests after use."""
        m, tools = self.mrr, {"note": 120, "take_photo": 40, "mark": 300, "dance": 400}
        if self.cfg["sounds"] and m.may("rover.sound-horn") and ((m.info.get("media") or {}).get("audioPlayback") or {}).get("enabled"):
            tools["honk"] = 300
        if self.cfg["sounds"] and m.may("rover.play-midi"):
            tools["tune"] = 600
        if self.cfg["mission_goal"] or self._addressed():       # by itself, with nobody listening, it would only talk to the walls
            tools["tell"] = 120
        if self._places():
            tools["return_to"] = 120
        if self.purpose and not self.cfg["mission_goal"] and time.time() - self.purpose["since"] > 600:
            tools["new_goal"] = 600
        return tools

    def _places(self):
        """Known places worth turning back to: not here, and not so far that the wheels have lost track."""
        return [n for n, (x, y, _) in self.place.landmarks.items() if n != brain.GOAL and 1 < self.place.relative(self.odo.pose, x, y)[1] < 9][-6:]

    @property
    def dark(self):
        return self.brightness < 45

    @property
    def brightness(self):
        """0..255. A room without light is at 5 to 35, a lit one hardly ever below 60."""
        if self.mrr.frame_seq != self._bright[0] and self.mrr.frame:
            with Image.open(io.BytesIO(self.mrr.frame)) as im:
                im.draft("L", (120, 90))
                self._bright = self.mrr.frame_seq, ImageStat.Stat(im.convert("L")).mean[0]
        return self._bright[1]

    def _roster(self):
        """Every robot on the server: name, colour, what it is up to."""
        people = [u for u in (self.mrr.session or {}).get("users") or [] if isinstance(u, dict) and u.get("roverId")]
        drivers = {str(u["roverId"]): str(u.get("nickname") or "")[:24] for u in people}
        out = []
        for r in self.mrr.roster:
            rid = str(r.get("id"))
            doing = ("driven by you" if rid == self.mrr.rover else "driven by " + drivers[rid] if drivers.get(rid)
                     else "on its dock" if (r.get("docking") or {}).get("phase") in ("charging", "docked") else "nobody driving")
            out.append({"name": r.get("name") or rid, "colour": r.get("color") or "", "doing": doing, "here": rid == self.mrr.rover,
                        "battery": (r.get("batteryState") or {}).get("percentDisplay")})
        return out

    def _robots(self):
        """Who the other robots are: people paint them in the colour they have in MRR."""
        rows, own, robots = [], "", self._roster()
        names = [colour_name(r["colour"]) for r in robots]
        for r, colour in zip(robots, names):
            if colour and "pale " + colour in names:
                colour = "bright " + colour         # two greens need telling apart
            if r["here"]:
                own = f"You are {'the ' + colour + ' robot ' if colour else ''}{r['name']}."
            else:
                rows.append(f"{r['name']} ({colour + ', ' if colour else ''}{r['doing']})")
        return " ".join(filter(None, [own, "The other robots here, by the colour of their shell or wrapped arms: " + "; ".join(rows) + ". Name one only when its shade clearly matches; otherwise just call it a robot." if rows else ""]))

    def _robots_in_mission(self):
        """Only when the mission is about one: otherwise it starts seeing robots everywhere."""
        names = [str(r.get(k)) for r in self.mrr.roster for k in ("id", "name") if r.get(k)]
        about = re.search(r"\b(robot|rover|roomba|" + "|".join(map(re.escape, names)) + r")", self.cfg["mission_goal"], re.I)
        return self._robots() if about else ""

    def _names(self):
        names = {self.cfg["nickname"], str(self.mrr.info.get("name") or "robot"), "slop", "slop ?driver", "driver", "robot", "bot"}
        return re.compile(r"\b(" + "|".join(n if n == "slop ?driver" else re.escape(n) for n in names) + r")\b", re.I)

    def _addressed(self):
        """Did a new message speak to the driver, rather than to the other people?"""
        now, names = time.monotonic(), self._names()
        for m in self.mrr.chat:
            if not m["mine"] and m["seq"] > self.chat_read and names.search(m["text"]):
                self.talking_until = now + 45       # answers to its answer rarely repeat the name
        return self.mrr.chat_seq > self.chat_read and now < self.talking_until

    def _chattiness(self):
        """Seconds between remarks of its own: more often while people are around."""
        heard = [m["at"] for m in self.mrr.chat if not m["mine"] and not m.get("bot") and m.get("at")]
        return 75 if heard and time.monotonic() - heard[-1] < 600 else 240

    def _chat(self):
        # Its own remarks only matter as part of a conversation; left in on their
        # own they get copied instead of the picture being looked at.
        rows, talking = [], False
        for m in list(self.mrr.chat)[-10:]:
            talking = not m["mine"] or talking and not rows[-1]["mine"]
            if talking:
                rows.append(m)
        rows = rows[-6:]
        return [{"name": "you" if m["mine"] else m["name"], "text": re.sub(r"https?://\S+", "(link)", m["text"])[:200], "new": m["seq"] > self.chat_read} for m in rows]

    def _situation(self, pose, seen=None, said=()):
        m, out, extra = self.mrr, [], []
        # On the dock the bumper and floor sensors press against the dock itself.
        if self.contacts.bump and not m.docked():
            out.append(f"Your bumper is pressed on the {self.contacts.bump} RIGHT NOW: something is touching you. back_up first.")
        if self.contacts.cliff and not m.docked():
            out.append("A floor sensor sees a drop-off at your front edge. back_up first.")
        if self.near.now and not m.docked():
            out.append("Without touching it, your bumper senses something within a few centimetres: " + Near.words(self.near.now) +
                       ". There is no room to drive that way.")
        b = m.battery()
        battery = ""
        if b["percent"] is not None:
            battery = f"Battery {b['percent']:.0f}%" + (", charging." if b["charging"] else ".")
            if b["low"] and not m.docked():
                battery += " LOW: get close to your dock with it in front of you, then use dock."
        if m.docked():
            extra.append("You are parked on your charging dock. undock backs you off it so you can drive." +
                         (" If parking was the mission, it is done." if self.cfg["mission_goal"] else ""))
        elif m.state.get("drivingMode") is False:
            extra.append("The wheels are asleep. undock wakes them up.")
        elif self.left_dock_at and math.dist(self.left_dock_at, pose[:2]) < .4:
            bearing, _ = self.place.relative(pose, .35, 0)
            if abs(bearing) < 50:
                extra.append("You just backed off your charging dock and it is right in front of you. "
                             "Driving forward would park you again: turn far away from it first.")
        if (m.session or {}).get("mode") == "turns":
            extra.append("Drivers take short turns here, so use your time: keep moving.")
        if m.state.get("headlightOn"):
            extra.append("Your headlight is on.")
        elif self.dark and not m.docked():
            extra.append("The picture is very dark." + (" Your headlight is off." if (m.info.get("headlight") or {}).get("enabled") else ""))
        for word, tool in (("laser", "laser"), ("look up", "look_up")):
            if word in self.cfg["mission_goal"].lower() and tool in self.actions():
                extra.append(f"Your mission is about {tool}: choose that action as soon as you face the right way.")
        half = round(min(self.lens.hfov, 150) / 2 / 5) * 5
        extra.append(f"The edges of the picture are {half} degrees left and right of straight ahead.")
        h = list(self.history)
        if len(h) >= 5 and "pose" in h[-5] and math.dist(h[-5]["pose"], pose[:2]) < .25 and not m.docked():
            extra.append("You have been in the same spot for your last 5 actions. Do something different now.")
        extra += self._so_far()
        self.chat_seen = m.chat_seq
        return brain.situation(
            mission=self.cfg["mission_goal"], purpose=(self.purpose or {}).get("goal", "") if self.cfg["own_goals"] else "", name=self.cfg["nickname"], history=h,
            chat=self._chat(), sensors=out, place=self.place.describe(pose), around=self._around(pose), battery=battery, extra=extra, seen=seen, hints=list(self.hints), giver=self.giver, said=said,
            album=[(caption[:70], round((time.monotonic() - t) / 60)) for caption, t in reversed(self.taken)], half=half, can=self.actions(), there=self._there_words(pose), robots=self._robots_in_mission() or (self._robots() if self.saw_robot else ""))

    def _there(self):
        """What it drove up to for the mission, as long as it is still next to it."""
        r = self.reached
        return r if r and math.dist(r["pose"][:2], self.odo.pose[:2]) < .6 else None

    def _there_words(self, pose):
        r = self._there()
        if not r:
            return ""
        spot = self.place.landmarks.get(brain.GOAL)
        where = " " + angle_words(self.place.relative(pose, *spot[:2])[0]) if spot else ""
        return (f"You found what your mission needs ({r['name']}), drove up to it and are right next to it now: it is{where}, within a step. "
                "This close your low camera only sees what is under or behind it, so not seeing it here means nothing. Do not search on. "
                "If there is more to the mission than getting here, do that now, right here. When all of it is done: done.")

    def _around(self, pose):
        return self.place.recall(pose, min(self.lens.hfov, 150) / 2)

    def _so_far(self):
        """The longer story its last few actions don't show."""
        e, out = self.effort, []
        if e["total"] > len(self.history):
            minutes = round((time.monotonic() - self.mission_since) / 60)
            out.append((f"You have been on this mission for {minutes} minutes: " if self.cfg["mission_goal"] and minutes else "So far: ") +
                       f"{e['total']} actions, {e['did go'] + e['did approach']} of them drives.")
        often = [f"{k[3:]} {n} times" for k, n in e.most_common() if k.startswith("by ") and n > 2][:3]
        if often:
            out.append("What kept you from getting through: " + ", ".join(often) + ". Another way round, or somewhere else, may work better.")
        return out

    # ---- the loop ----------------------------------------------------------
    async def _drive(self):
        errors = 0
        while True:
            await asyncio.sleep(.05)
            try:
                wait = self._why_waiting()
                if wait:
                    self.phase = wait
                    if self._someone_wrote():
                        await self._chat_only()
                    else:
                        await asyncio.sleep(.3)
                    continue
                if self.cfg["run_mode"] == "drive" and not self.mrr.docked():
                    await self._level_camera()
                    await self._make_light()
                if self.cfg["run_mode"] == "drive":
                    await self._headlight()
                await self._take_requests()
                await self._maybe_choose_name()
                await self._review_goal()
                await self._maybe_choose_goal()
                await self._decide()
                errors = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                errors += 1
                self.problem = (str(e) or type(e).__name__)[:200]
                self.event("error", text=self.problem)
                await self.pilot.halt("stopped: your last answer failed")
                await asyncio.sleep(min(10, errors))

    def _why_waiting(self):
        m = self.mrr
        if not self.llm.ready:
            return "Model: " + self.llm.state
        if not self.cfg["mrr_url"]:
            return "Set the MRR server address in Settings"
        if self.cfg["run_mode"] == "paused":
            return "Stopped, " + ("leaving MRR" if m.connected else "not on MRR")
        if not m.connected or m.session is None:
            return "Connecting to MRR"
        if not m.rover:
            return "Waiting for a rover" + (", " + m.closed() if m.closed() else "")
        if not m.roomba(m.rover):
            return "Not a Roomba: waiting for one that is free"
        if self.cfg["run_mode"] == "drive" and not m.permitted():
            return "Waiting for its turn"
        if m.dock_busy():
            # Left over from before this driver started, or from someone else.
            self.busy_since = self.busy_since or time.monotonic()
            if self.cfg["run_mode"] == "drive" and time.monotonic() - self.busy_since > 45:
                self.busy_since = 0
                asyncio.create_task(self._cancel_docking())
            return "Rover is " + (m.dock.get("phase") or "docking")
        self.busy_since = 0
        if not m.seeing():
            return "Waiting for the camera"
        return ""

    def _someone_wrote(self):
        return (self.llm.ready and self.mrr.connected and self.cfg["run_mode"] == "drive"
                and self._addressed() and time.monotonic() - self.last_said > 6)

    async def _chat_only(self):
        upto = self.mrr.chat_seq
        lines = ["Your name: " + self.cfg["nickname"] + ".", "Status: " + self.phase + "."]
        if self.cfg["own_goals"] and self.purpose:
            lines.append("The overall goal you chose for yourself: " + self.purpose["goal"])
        if self.history:
            lines.append("Last thing you did: " + self.history[-1]["did"] + " -> " + self.history[-1]["result"])
        if found := [f["name"] for f in self.finds.list() if not VAGUE.search(f["name"])]:
            lines.append("Things you have seen in this building: " + ", ".join(list(dict.fromkeys(found))[:30]))
        if self.store.facts():
            lines.append("You remember: " + " | ".join(self.store.facts()))
        lines += ["Chat:"] + [("NEW " if c["new"] else "") + f"{c['name']}: {c['text']}" for c in self._chat()]
        self.chat_read = upto
        epoch = self.epoch
        d = json.loads(await self.llm.see(brain.CHAT_SYSTEM, "\n".join(lines), [], brain.CHAT_SCHEMA, 140, .5))
        if epoch != self.epoch:
            return
        if d.get("remember"):
            self.store.remember(d["remember"])
        await self._say(d.get("say"), True)

    async def _say(self, text, replying, photo=None):
        """Send a chat message, with a photo from the album (its number) if there is one to share."""
        text = " ".join(re.sub(r"https?://\S+", "", str(text or "")).split())[:220]
        key = text.casefold()
        gap = 6 if replying else self._chattiness()
        if len(text) < 2 or key in self.said or time.monotonic() - self.last_said < gap:
            return
        self.said.append(key)
        self.last_said = time.monotonic()
        try:
            link = await self._share(photo)
            if link and self.cfg["speak_aloud"]:
                await self.mrr.say(text, True)      # nobody wants a link read out loud
                await self.mrr.say(link)
            else:
                await self.mrr.say(f"{text} {link}".strip(), self.cfg["speak_aloud"])
            self.event("say", text=f"{text} {link}".strip())
            self.talking_until = time.monotonic() + 40      # an answer may well not use its name
        except Exception as e:
            self.event("error", text="Chat failed: " + str(e)[:120])

    async def _tell(self, about):
        """Something longer, in pieces with time to speak each. It writes it itself, from what it really did."""
        epoch, s = self.epoch, self.store
        self.phase = "Thinking of what to tell"
        goal = self.purpose or {}
        # Other ones each time, so that the stories are not all the same.
        seen = list(dict.fromkeys(f["name"] for f in self.finds.list() if not VAGUE.search(f["name"])))
        d = json.loads(await self.llm.see(brain.TELL_SYSTEM, brain.tell(
            about, self.cfg["nickname"], mission=self.cfg["mission_goal"], things=random.sample(seen, min(12, len(seen))),
            goal=goal.get("goal", ""), deeds=list(goal.get("deeds") or ())[-5:],
            photos=[caption[:90] for caption, _ in self.taken], notes=s.facts()[-8:],
            lately=[f"{h['did']} -> {h['result']}" for h in self.history],
            chat=[f"{c['name']}: {c['text']}" for c in self._chat()]), [], brain.TELL_SCHEMA, 420, .8))
        parts = [p for p in (" ".join(re.sub(r"https?://\S+", "", p).split()) for p in d["parts"]) if len(p) > 1]
        self.phase = "Telling"
        for n, part in enumerate(parts):
            if epoch != self.epoch:
                return "was interrupted"
            await self.mrr.say(part, self.cfg["speak_aloud"])
            self.event("say", text=part)
            self.last_said = time.monotonic()
            self.said.append(part.casefold())
            if n < len(parts) - 1:
                await asyncio.sleep(max(3, len(part) / 14))         # about as long as it takes to speak it
        self.talking_until = time.monotonic() + 60
        return "told it, " + str(len(parts)) + " pieces: " + parts[0][:60]

    def _keep(self, jpeg, caption):
        """Put a picture in the album. Returns its number, or None if that failed."""
        try:
            return self.album.add(jpeg, caption, self.mrr.info.get("name") or self.mrr.rover or "")
        except Exception as e:
            self.event("error", text="Photo not saved: " + (str(e) or type(e).__name__)[:120])

    async def _share(self, number):
        """A public link to the picture, or "" when there is none: chat goes out either way."""
        if not number or not self.cfg["photos"] or time.monotonic() - self.last_photo < 45:
            return ""
        self.last_photo = time.monotonic()
        try:
            link = await photos.upload(self.http, self.album.file(number).read_bytes())
            self.album.link(number, link)
            return link
        except Exception as e:
            self.event("error", text="Picture not shared: " + (str(e) or type(e).__name__)[:300])
            return ""

    async def _decide(self):
        # One picture, one decision, one move, and only then the next picture.
        self.phase = "Standing still for the next picture"
        await self._settle()
        epoch, actions = self.epoch, self.actions()
        self._heard()
        jpeg, taken = self.view, _ = self.mrr.frame, self.mrr.frame_at
        pose = self.odo.at(taken - .15)
        pictures = [("", await asyncio.to_thread(resize, jpeg, 960, self.body))]
        began, seen, finds = time.monotonic(), None, None
        self.phase = "Thinking"
        self._show(pictures[0][1], taken)
        if self.mrr.docked():
            self.sight = {"id": self.shown["id"], "known": len(self.views.kept), "matches": 0, "why": "it is on its dock"}
        else:
            sight = asyncio.create_task(self._sight(jpeg, self.shown, pictures[0][1]))      # takes less time than the look
            mission = self.cfg["mission_goal"]
            seen = json.loads(await self.llm.see(brain.EYES, brain.eyes(mission, self._robots_in_mission()), pictures, brain.eyes_schema(mission), 330, .1))
            if epoch != self.epoch:
                return
            sight, note = await sight
            pose = self._locate(sight, pose, note)
            self._mark(seen)
            finds = asyncio.create_task(asyncio.to_thread(self._look_up, pictures[0][1], brain.boxes(seen["things"])))
            actions = self.actions()            # it may have hit something meanwhile
            spot = self.place.landmarks.get(brain.GOAL)
            if spot and not self._there() and seen.get("goal_in_view") is False and math.dist(spot[:2], pose[:2]) < 1:
                self.place.landmarks.pop(brain.GOAL)            # it went there, and that was not it
        replying = self._addressed()
        talk = replying or time.monotonic() - self.last_said > self._chattiness()
        around = [] if self.mrr.docked() else self._around(pose)
        if around and "turn_left" in actions:
            actions = actions + ["turn_to"]     # it mixes up left and right, but not what it wants to face
        text = self._situation(pose, seen, list(self.said)[-5:] if talk and not replying else ())
        shape = brain.schema(actions, seen and seen.get("goal_in_view"), talk, self.cfg["photos"], self._places(), self.mrr.state.get("headlightOn"), around, bool(self._there()))
        answer = await self.llm.see(brain.SYSTEM, text, pictures, shape, 330)
        d = brain.parse(answer, actions, seen)
        self.sights.append(d["see"][:120])
        # Names are only given right after it spotted a robot by itself; told them
        # all the time, it recognises old friends in every pink tube.
        self.saw_robot = not self.saw_robot and bool(re.search(r"\b(robot|roomba|rover)\b", d["see"], re.I))
        took = time.monotonic() - began
        self.seconds.append(took)
        if epoch != self.epoch:
            return
        self.place.looked(pose)
        self._note_things(d, pose, finds and await finds)
        self.decision, self.decisions = {**d, "did": brain.describe_action(d), "options": actions, "seconds": round(took, 1)}, self.decisions + 1
        self.ai_text = text
        self._mark(seen, d)
        self.chat_read = self.chat_seen
        if self.cfg["run_mode"] == "observe":
            self._record(d, "not carried out: observe mode", pose)
            await asyncio.sleep(2)
            return
        if d["say"] and d["act"] != "take_photo":       # that one is posted with its caption
            asyncio.create_task(self._say(d["say"], replying, self._keep(jpeg, d["say"]) if d["photo"] else None))
        self.doing = {"did": brain.describe_action(d), "plan": d["plan"], "picture": self.shown["id"], "at": time.monotonic(), "result": ""}
        await self._act(d, pose)

    def _show(self, jpeg, taken=None, ahead=True):
        """For the dashboard: the picture the model is looking at from now on. ahead: it shows what the live camera shows."""
        self.llm.calls.clear()
        self.shown = {"id": self.shown["id"] + 1, "taken": taken or time.monotonic(), "marks": [], "dot": None, "ahead": ahead}
        self.pictures.append((self.shown["id"], jpeg))

    def picture(self, number):
        """One it was shown lately, or one it still knows a place by."""
        return dict(self.pictures).get(number) or next((k[6][2] for k in list(self.views.kept) if k[6] and k[6][0] == number), None)

    def _mark(self, seen, d=None):
        """What the model marked in the picture it was shown last."""
        self.shown["marks"] = self._marks(seen or {}, d)
        if d and d["act"] in ("go", "approach", "push"):
            self.shown["dot"] = [d["x"], d["y"]]

    @staticmethod
    def _marks(seen, d=None):
        whole = [t for t in seen.get("things") or () if len(t.get("bbox_2d") or ()) == 4]       # it may still be writing
        marks = [[name, box, ""] for name, box in brain.boxes(whole)]
        goal = (d or {}).get("bbox_2d") or seen.get("bbox_2d") or ()
        return marks + ([[(d or {}).get("to") or "the goal", goal, "goal"]] if len(goal) == 4 else [])

    def _record(self, d, result, pose=None):
        pose = pose or self.odo.pose
        entry = {"did": brain.describe_action(d), "result": result, "plan": d["plan"], "pose": (pose[0], pose[1])}
        self.history.append(entry)
        if self.doing and self.doing["did"] == entry["did"]:
            self.doing["result"] = result
        self.effort["did " + d["act"]] += 1
        self.effort["total"] += 1
        blocker = re.match(r"not driven: (.+?) is in the way", result)
        if blocker or d.get("short"):
            self.effort["by " + (blocker[1] if blocker else d["short"]).lower()] += 1
        self.tally["refused"] += result.startswith("not driven")
        self.event("decision", see=d["see"], plan=d["plan"], did=entry["did"], result=result,
                   seconds=round(self.seconds[-1], 2) if self.seconds else None)
        return entry

    async def _move(self, d, move):
        """Carry out a move until it ends and the rover stands still again."""
        turned_from = None
        if move.kind == "turn" and not self.lens_locked and self.body and self.lens_tries < 20 and abs(move.heading - self.odo.heading) > math.radians(45):
            # Until the lens is measured, pause early in the turn: pictures a
            # small known angle apart are what the measurement needs.
            way = math.copysign(math.radians(25), move.heading - self.odo.heading)
            self.lens_tries += 1
            before, turned_from = self.mrr.frame, self.odo.heading
            part = self.pilot.start(Move("turn", heading=turned_from + way))
            await part.done.wait()
            if part.ok and before:
                await self._settle()
                await self._learn_lens(before, self.mrr.frame, math.degrees(self.odo.heading - turned_from))
        before, before_heading = self.mrr.frame, self.odo.heading
        began_at = self.odo.pose if turned_from is None else (*self.odo.pose[:2], turned_from)
        self.pilot.cruise = self._cruise()
        self.pilot.start(move)
        move.start = began_at
        self.rec.write("move", did=brain.describe_action(d), move=move.kind, pose=self.odo.pose, target=move.target, heading=move.heading,
                       distance=move.distance, push=move.push, speed=self.pilot.cruise, lens=[self.lens.hfov, self.lens.model, self.lens.height, self.lens.pitch])
        entry = self._record(d, "still moving", self.odo.pose)
        self.phase = {"go": "Driving", "turn": "Turning", "back": "Backing up"}[move.kind]

        doing = self.doing
        self.near.closest.clear()

        async def finish():
            await move.done.wait()
            entry["result"] = self._outcome(move)
            if move.ok and d.get("short"):
                entry["result"] += f"; stopped before {d['short']}, which was in the way"
            close = {k: v for k, v in self.near.closest.items() if v > 400}
            if move.kind == "go" and close and "bumped" not in entry["result"] and not move.push:
                entry["result"] += "; your bumper sensed, without touching: " + Near.words(close)
            if move.kind == "go":
                self.tally["forward"] += 1
                self.tally["bumps"] += "bumped" in entry["result"]
            if doing:
                doing["result"] = entry["result"]
            self.event("result", did=entry["did"], result=entry["result"])
        task = asyncio.create_task(finish())
        await task
        await self._settle()
        if move.kind == "turn" and before and self.mrr.frame:
            await self._learn_lens(before, self.mrr.frame, math.degrees(self.odo.heading - before_heading))

    async def _settle(self, since=0):
        """Wait for a picture taken after the rover came to rest, going by its wheels. The video runs about 0.1 s behind."""
        began = time.monotonic()
        while (now := time.monotonic()) - began < 3:
            rest = max(since, self.pilot.ended, self.odo.moved_at)
            if not self.pilot.moving and now - rest > .25 and self.mrr.frame_at > rest + .15:
                return
            await asyncio.sleep(.03)

    def _cruise(self):
        private = self.mrr.info.get("private") or {}
        safety = private.get("safety") or {}
        limits = [self.mrr.info.get("maxWheelSpeed"), safety.get("speedLimitMaxWheelSpeed") if private.get("enabled") and safety.get("speedLimitEnabled") and (self.mrr.session or {}).get("role") != "lockdown" else None]
        return min([self.cfg["speed"]] + [v for v in limits if type(v) in (int, float) and v > 0])       # the server cuts off each wheel by itself, which bends the way

    def _outcome(self, m):
        x, y, h = self.odo.pose
        dist = math.dist((x, y), m.start[:2])
        if m.kind == "turn":
            deg = math.degrees(h - m.start[2])
            text = f"turned {abs(deg):.0f} degrees {'left' if deg > 0 else 'right'}"
        elif m.kind == "back":
            text = f"backed up {dist * 100:.0f} cm"
        else:
            text = f"drove {dist:.1f} m" + (", arrived" if m.result == "done" else "")
            if m.push:
                text = (f"touched it and pushed for {(self.odo.travelled - m.touched) * 100:.0f} cm" if m.touched is not None
                        else f"drove {dist:.1f} m but touched nothing")
        return text if m.ok else text + ", then " + m.result

    async def _act(self, d, pose):
        a = d["act"]
        if a in ("go", "approach", "push"):
            bearing, dist = self.lens.floor_point(d["x"] / 1000, d["y"] / 1000, self._aspect())
            if a == "approach" and dist < 4:
                # Remember where the thing itself is, so it can be found again after a detour.
                # Not if it hangs or stands on something: the floor says nothing about its distance then.
                self.place.landmark(d["to"], pose[0] + dist * math.cos(angle_of(pose, bearing)),
                                    pose[1] + dist * math.sin(angle_of(pose, bearing)))
            in_path = self._first_hit(pose, bearing, dist, {"approach": .3, "push": .12}.get(a, 0))
            if a == "push" and in_path:
                if in_path[0] < dist + CAMERA_AHEAD - .1:
                    in_path = 0, in_path[1]             # it would climb on that instead
                else:
                    in_path = None
            if in_path:
                gap, thing = in_path                # from the middle of the rover
                if gap < CLEAR + .15:
                    self._record(d, f"not driven: {thing} is in the way there, you are too wide to pass. " + self._room(d, pose))
                    return
            # A thing pointed at above the floor line is far or tall: head for it, then look again.
            far = min(dist, brain.MAX_LEG if a == "go" or dist < 4 else 1.5)
            # Camera sits ahead of the wheels, so the spot is that much farther from the centre.
            angle, front = angle_of(pose, bearing), CAMERA_AHEAD
            x = pose[0] + front * math.cos(pose[2]) + far * math.cos(angle)
            y = pose[1] + front * math.sin(pose[2]) + far * math.sin(angle)
            if dist > .3:
                # Stop with the robot's nose, not its centre, at the spot.
                short = {"approach": .25, "push": -PUSH}.get(a, .17)
                x, y = x - short * math.cos(angle), y - short * math.sin(angle)
            if in_path:
                # Use the open floor there is, and stop before the thing.
                (sx, sy, _), room = self.odo.pose, in_path[0] - CLEAR
                if room < math.dist((sx, sy), (x, y)):
                    way = math.atan2(y - sy, x - sx)
                    x, y, d["short"] = sx + room * math.cos(way), sy + room * math.sin(way), in_path[1]
            if a != "push" and self.place.in_the_way(self.odo.pose, (x, y)):
                self._record(d, "not driven: that line goes straight back into what you just hit. Turn well away or pick a spot far to the side")
                return
            self.contacts.pushing = a == "push"
            try:
                move, epoch = Move("go", target=(x, y), label=d["to"], push=PUSH if a == "push" else 0), self.epoch
                await self._move(d, move)
            finally:
                self.contacts.pushing = False
            # Next to something tall the camera loses it, so that it got there has to come from the wheels.
            # A bump just before the spot is the thing itself, or what it sits on.
            if a == "approach" and d["to"] == brain.GOAL and dist < 4 and epoch == self.epoch and math.dist(self.odo.pose[:2], (x, y)) < (.15 if move.ok else .4) and not d.get("short"):
                self.reached = {"name": d.get("name") or "it", "pose": self.odo.pose, "picture": self.view, "at": time.monotonic()}
        elif a in ("turn_left", "turn_right"):
            deg = d["degrees"] * (1 if a == "turn_left" else -1)
            await self._move(d, Move("turn", heading=pose[2] + math.radians(deg)))
        elif a == "turn_to":
            bearing = next((b for b, _, what in self._around(pose) if what == d["what"]), 0)
            await self._move(d, Move("turn", heading=pose[2] + math.radians(bearing)))
        elif a == "return_to":
            self.used[a] = time.monotonic()
            spot = self.place.landmarks.get(d["place"], (0, 0))
            await self._move(d, Move("turn", heading=self.odo.heading + math.radians(self.place.relative(self.odo.pose, *spot[:2])[0])))
        elif a == "back_up":
            await self._move(d, Move("back", distance=d["cm"] / 100))
        else:
            await self._other(d)

    def _look_up(self, picture, things):
        """Find the things it boxed in its index, by their photos."""
        return {tuple(box): f for (_, box), f in zip(things, self.finds.recognise(picture, things))} if not self.dark else {}

    def _note_things(self, d, pose, finds=None):
        """Put the things it boxed on the floor plan, from where the picture was taken, and in the index."""
        aspect = self._aspect()
        eye = pose[0] + CAMERA_AHEAD * math.cos(pose[2]), pose[1] + CAMERA_AHEAD * math.sin(pose[2])
        fresh, photos = [], []
        for name, box in d["boxes"]:
            points = [(eye[0] + r * math.cos(angle_of(pose, b)), eye[1] + r * math.sin(angle_of(pose, b)))
                      for b, r in footprint(self.lens, [v / 1000 for v in box], aspect)]
            if points:
                fresh.append((name or "something", points, time.monotonic()))
                photos.append((finds or {}).get(tuple(box)))
        known = self.place.see_things(fresh, pose, [f and f[2] for f in photos])
        for (name, *_), f, k in zip(fresh, photos, known):
            if not f or VAGUE.search(name):
                continue
            # A photo it does not know, of a thing that stands where a known one does and is called alike, shows another side of that.
            number = f[2] or (k.find if k.find in self.finds.items and brain.alike(name, self.finds.name(k.find)) else None)
            try:
                k.find = self.finds.add(name, f[0], f[1], number, self.mrr.info.get("name") or self.mrr.rover or "", f[3])
                k.label = self.finds.name(k.find)
            except OSError as e:
                self.event("error", text="Photo not saved: " + str(e)[:100])

    def _first_hit(self, pose, bearing, dist, touch=0):
        """What the rover would hit on the way to a spot seen from pose: (metres, name) or None."""
        far, eye = min(dist, 6), CAMERA_AHEAD
        spot = (pose[0] + eye * math.cos(pose[2]) + far * math.cos(angle_of(pose, bearing)),
                pose[1] + eye * math.sin(pose[2]) + far * math.sin(angle_of(pose, bearing)))
        x, y, _ = self.odo.pose
        return self.place.first_on_the_way((x, y), math.atan2(spot[1] - y, spot[0] - x), min(math.dist(spot, (x, y)), brain.MAX_LEG),
                                           spot if touch else None, around=touch)

    def _room(self, d, pose):
        """Which x at the same height in the picture leave room for the whole rover, in words."""
        spans, aspect = [], self._aspect()
        for x in range(100, 901, 25):
            bearing, dist = self.lens.floor_point(x / 1000, d["y"] / 1000, aspect)
            hit = self._first_hit(pose, bearing, dist)
            if not hit or hit[0] > 1:
                if spans and spans[-1][1] == x - 25:
                    spans[-1][1] = x
                else:
                    spans.append([x, x])
        spans = [s for s in spans if s[1] - s[0] >= 50]
        if not spans:
            return "Nothing ahead has room for you: turn"
        return "Past the things you listed there is room for you at x " + " or ".join(f"{a} to {b}" for a, b in spans[:3]) + ", or turn"

    async def _other(self, d):
        a, m = d["act"], self.mrr
        result, finished, picture, number = "done", "", None, None
        self.phase = a.replace("_", " ").capitalize()
        try:
            if a == "wait":
                began, seen = time.monotonic(), m.chat_seq
                while time.monotonic() - began < d["seconds"] and m.chat_seq == seen:
                    await asyncio.sleep(.2)
                result = "waited"
            elif a == "undock":
                was = m.docked()
                await m.command("undock", {"speed": self._cruise()})
                began = time.monotonic()
                while time.monotonic() - began < 15 and (time.monotonic() - began < .8 or not m.can_move()):
                    await asyncio.sleep(.1)
                if not m.can_move():
                    result = "did not come off the dock"
                elif was:
                    stuck = set(self.contacts.stuck)
                    self._new_place()
                    self.contacts.stuck |= stuck
                    self.left_dock_at = (0, 0)
                    self.place.landmark("charging dock", .35, 0)
                    result = "backed off the dock"
                else:
                    result = "wheels are awake"
            elif a == "dock":
                await m.command("autoDock")
                began = time.monotonic()
                while time.monotonic() - began < 45 and m.permitted() and not m.docked():
                    await asyncio.sleep(.3)
                    if time.monotonic() - began > 6 and not m.dock_busy():
                        break
                await self._cancel_docking()
                result = "parked on the dock" if m.docked() else "could not find the dock"
            elif a == "look_up":
                self.last_up = time.monotonic()
                await self._tilt(up=True)
                picture = self.mrr.frame
                await self._tilt()
                picture = await asyncio.to_thread(resize, picture, 960)
                self._show(picture, ahead=False)
                saw = json.loads(await self.llm.see(brain.LOOK_UP, brain.LOOK_UP_ASK, [("", picture)],
                                                    brain.LOOK_UP_SCHEMA, 90, .2))["saw"]
                self.sights.append(saw)
                result = "up there: " + saw
                self._deed("looked up and saw: " + saw)
                finished = re.search(r"\blook(ing)? up\b", self.cfg["mission_goal"], re.I) and saw
            elif a == "tell":
                result = await self._tell(d["about"])
            elif a == "laser":
                self.last_laser, self.laser_on = time.monotonic(), True
                try:
                    await m.command("laser", {"laser": {"action": "on"}})
                    await asyncio.sleep(4)
                finally:
                    await self._laser_off()
                result = "shone the laser for 4 seconds"
                finished = "laser" in self.cfg["mission_goal"].lower() and "Laser done."
            elif a == "headlight" and m.state.get("headlightOn") is d["on"]:
                result = f"it was {'on' if d['on'] else 'off'} already"
            elif a == "headlight":
                await m.command("headlight", {"headlight": {"action": "on" if d["on"] else "off"}})
                self.lamp_at = time.monotonic() + 600           # someone asked for it, so it stays that way for a while
            elif a == "honk":
                await m.command("horn", {"horn": {"action": "start", "waveform": "sine", "freqs": [440, 554, 659]}})
                try:
                    await asyncio.sleep(.5)
                finally:
                    await m.command("horn", {"horn": {"action": "stop"}})
            elif a == "tune":
                await m.command("song", {"song": {"slot": 0, "notes": [{"note": n, "duration": d["beat"]} for n in d["notes"][:12]]}})
                await asyncio.sleep(len(d["notes"]) * d["beat"] / 64)
            elif a == "dance":
                start = self.odo.heading
                for way in (35, -35, 35, 0):
                    move = self.pilot.start(Move("turn", heading=start + math.radians(way)))
                    await move.done.wait()
                    if not move.ok:
                        result = "dance interrupted: " + move.result
                        break
            elif a == "note":
                kept = self.store.remember(d["text"])
                result = "noted" if kept else "you have that in your notebook already, or it says too little"
                if kept:
                    self._deed("noted: " + d["text"])
            elif a == "take_photo":
                number = self._keep(self.view, d["caption"])
                result = "it is in your album" if number else "could not save it"
                if number:
                    self.taken.append((d["caption"], time.monotonic()))
                    self._deed("took a photo: " + d["caption"])
                if number and re.search(r"\b(photo|picture|pic|snapshot)\b", self.cfg["mission_goal"], re.I):
                    finished = d["caption"] or "Photo taken."       # offered only with the goal in sight
                elif number and self.cfg["photos"]:
                    asyncio.create_task(self._say(d["caption"], True, number))
            elif a == "mark":
                self.place.landmark(d["name"] or "marked spot", *self.odo.pose[:2])
            elif a == "new_goal":
                self.end_goal()
            elif a == "done":
                verdict = await self._check_done()
                if verdict:
                    result = "not finished: " + verdict
                    if "look shows" in verdict:             # it was not that; else it is there, and something is left to do
                        self.place.landmarks.pop(brain.GOAL, None)
                        self.reached = None
                else:
                    self._record(d, "mission finished")
                    goal = self.cfg["mission_goal"]
                    self.new_mission("")
                    await self._say("Done: " + goal, True, self._keep(self.mrr.frame, "Done: " + goal))
                    return
        except Exception as e:
            result = "failed: " + (str(e) or type(e).__name__)[:100]
        self._record(d, result)
        self.used[a] = time.monotonic()
        if finished:                # asked to do just this, so there is nothing to go and find
            self.new_mission("")
            await self._say(finished, True, number or picture and self._keep(picture, finished))

    async def _check_done(self):
        """Empty if a fresh look agrees the mission is finished, else what it saw instead."""
        if self.mrr.docked():
            return ""
        await self._settle()
        there = self._there()           # then it is the picture it saw it in that counts
        taken, picture = self.mrr.frame_at, await asyncio.to_thread(resize, there["picture"] if there else self.mrr.frame, 960, self.body)
        self._show(picture, taken, ahead=not there)
        d = json.loads(await self.llm.see(brain.EYES, brain.check(self.cfg["mission_goal"], list(self.hints), self._robots_in_mission()),
                                          [("", picture)], brain.CHECK_SCHEMA, 80, .1))
        if not d["is_goal"]:
            return f"a second look shows {d['main_thing']}, not what the mission asks for. Keep looking"
        if not d["close"] and not there:
            return "it is in sight but you are not next to it yet"
        did = [f"{h['did']} -> {h['result']}" for h in self.history if h["did"] != "done"]
        d = json.loads(await self.llm.see(brain.PARTS_SYSTEM, brain.parts(self.cfg["mission_goal"], did), [], brain.PARTS_SCHEMA, 330, .1))
        left = [p["part"] for p in d["parts"] if not 0 < p["deed"] <= len(did)]
        return "still to do: " + "; ".join(left) if left else ""

    # ---- lens --------------------------------------------------------------
    def _aspect(self):
        with Image.open(io.BytesIO(self.mrr.frame)) as im:
            return im.width / im.height

    async def _learn_lens(self, before, after, turned):
        if self.lens_locked or not self.body:            # its own bars would spoil the measurement
            return
        scores = await asyncio.to_thread(lens_scores, before, after, turned, self.body)
        if not scores:
            return
        self.lens_turns.append(scores)
        found = settled(list(self.lens_turns))
        if found:
            # Settled: a lens does not change, and later outliers only do harm.
            self.lens_locked = True
            self.lens = Lens(*found, self.lens.height, self.lens.pitch)
            self.store.put("lens:" + self.mrr.rover, json.dumps([*found, True]))
            self.event("camera", text=f"Measured camera: {found[0]} degrees wide, {found[1]}")

    async def _learn_floor(self):
        """Measure the camera's height and tilt from how the floor streams past on straight drives."""
        while True:
            await asyncio.sleep(.1)
            with contextlib.suppress(OSError):
                await self._learn_floor_once()
                await self._learn_body()

    async def _learn_body(self):
        """Find its own bars in the picture: what stays put wherever it goes. Pictures for the model leave them out."""
        m, here = self.mrr, self.odo.pose
        if self.body or not m.rover or not m.frame or not self.levelled or not m.can_move() or not m.seeing() or self.phase == "Look up":
            return
        if self.body_from and math.dist(self.body_from[:2], here[:2]) < .3 and abs(self.body_from[2] - here[2]) < .5:
            return
        self.body_from, rid = here, m.rover
        self.body_views.append(await asyncio.to_thread(upright_edges, m.frame))
        if len(self.body_views) < 20 or rid != m.rover:
            return
        self.body = await asyncio.to_thread(own_body, self.body_views)
        self.body_views = []
        self.store.put("body:" + rid, json.dumps(self.body))
        found = [side for side, line in zip(("left", "right"), self.body) if line]
        self.event("camera", text="Found its own bars in the picture: " + (" and ".join(found) or "none"))

    async def _learn_floor_once(self):
        m, move, rid = self.mrr, self.pilot.move, self.mrr.rover
        if self.floor_locked or not self.lens_locked or not move or move.kind != "go" or not m.frame:
            self.floor_from = None
            return
        now = m.frame_seq, m.frame, self.odo.at(m.frame_at - .15)
        if not self.floor_from:
            self.floor_from = now
            return
        (seq, before, (x0, y0, h0)), (x1, y1, h1) = self.floor_from, now[2]
        forward = (x1 - x0) * math.cos(h0) + (y1 - y0) * math.sin(h0)
        if now[0] == seq or forward < .1 and abs(h1 - h0) < .05:
            return
        self.floor_from = now
        if forward > .35 or abs(h1 - h0) > .05:
            return
        scores = await asyncio.to_thread(floor_scores, before, now[1], forward, math.degrees(h1 - h0), self.lens)
        if not scores or rid != m.rover:
            return
        # A high camera looking down and a low one looking up see nearly the same floor go by.
        # Rovers built alike have it at the same height, which leaves only the tilt to find.
        height = json.loads(self.store.get("height:" + self._built(rid)) or "null")
        if height:
            scores = {k: v for k, v in scores.items() if k[0] == height}
            if not scores:
                return
        self.floor_drives.append(scores)
        found = settled(list(self.floor_drives), 12, 1)
        if found:
            self.floor_locked = True
            self.lens = Lens(self.lens.hfov, self.lens.model, found[0] / 100, found[1])
            self.store.put("floor:" + rid, json.dumps(found))
            self.event("camera", text=f"Measured camera: {found[0]} cm above the floor, tilted {found[1]} degrees")

    # ---- dashboard ---------------------------------------------------------
    def now(self):
        """What changes many times a second: the question it is answering and the move it is making."""
        m, t, move, shown = self.mrr, time.monotonic(), self.pilot.move, self.shown
        calls = [{"call": CALLS.get(c["system"], "think"), "picture": bool(c["pictures"]), "seconds": round((c["ended"] or t) - c["began"], 1),
                  "stage": "done" if c["ended"] else "writing" if c["text"] else "reading", "says": partial(c["text"]), "raw": c["text"]} for c in list(self.llm.calls)]
        marks = shown["marks"]
        if not marks and calls and calls[-1]["call"] == "look":
            marks = self._marks(calls[-1]["says"])
        doing = self.doing and {**self.doing, "at": round(t - self.doing["at"], 1)}
        return {
            "phase": self.phase, "problem": self.problem, "rev": [self.decisions, self.events[-1]["ts"] if self.events else 0, m.chat_seq],
            "shown": {"id": shown["id"], "age": round(t - shown["taken"], 1), "marks": marks, "dot": shown["dot"], "ahead": shown["ahead"]}, "calls": calls,
            "doing": doing, "move": self._progress(move), "aim": self._aim(move), "tags": self._tags(), "sight": self.sight,
            "pose": [round(v, 3) for v in self.odo.pose], "target": move.target if move and move.kind == "go" else None,
            "media": m.media if m.connected else "off", "frame_age": round(t - m.frame_at, 1) if m.frame and m.connected else None,
        }

    def _progress(self, move):
        """How far along the current move is: {"left", "whole", "unit"}."""
        if not move:
            return None
        (x, y, h), start = self.odo.pose, move.start
        if move.kind == "turn":
            return {"kind": "turn", "left": round(abs(math.degrees(move.heading - h))), "whole": round(abs(math.degrees(move.heading - start[2]))), "unit": "°"}
        if move.kind == "back":
            return {"kind": "back", "left": round(100 * max(0, move.distance - math.dist((x, y), start[:2]))), "whole": round(100 * move.distance), "unit": " cm"}
        return {"kind": "go", "left": round(math.dist((x, y), move.target), 1), "whole": round(move.planned, 1), "unit": " m"}

    def _aim(self, move):
        """Where the current move leads, as points (0..1) in the live picture: along the floor, or upright for a turn."""
        if not move or move.kind == "back" or not self.mrr.frame:
            return []
        x, y, h = self.odo.at(self.mrr.frame_at - .15)
        if move.kind == "turn":
            a = move.heading - h
            if abs(a) > math.radians(min(85, self.lens.hfov / 2)):
                return []
            spots = [(-math.sin(a), up, math.cos(a)) for up in (.25, 0, -.25)]
        else:
            dx, dy = move.target[0] - x, move.target[1] - y
            return [q for i in range(1, 13) if (q := self._on_screen(x + dx * i / 12, y + dy * i / 12))]
        points = [self.lens.pixels(*s, self._aspect()) for s in spots]
        return [(round(float(u), 3), round(float(v), 3)) for u, v in points]

    def _on_screen(self, x, y):
        """Where a spot on the floor is in the live picture (0..1), or None if it is behind the camera."""
        px, py, h = self.odo.at(self.mrr.frame_at - .15)
        dx, dy = x - px, y - py
        ahead, left = dx * math.cos(h) + dy * math.sin(h) - CAMERA_AHEAD, dy * math.cos(h) - dx * math.sin(h)
        if ahead < .02:
            return None
        u, v = self.lens.pixels(-left, -self.lens.height, ahead, self._aspect())
        return round(float(u), 3), round(float(v), 3)

    def _tags(self):
        """The things it boxed lately, pinned to the floor in the live picture: [name, left end, right end]."""
        if not self.mrr.frame:
            return []
        t, tags = time.monotonic(), []
        for name, points, seen in list(self.place.things):
            ends = [self._on_screen(*points[i]) for i in (0, -1)] if t - seen < 12 else [None]
            if all(ends) and max(ends[0][0], ends[1][0]) > .03 and min(ends[0][0], ends[1][0]) < .97:
                tags.append([name, *ends])
        return tags

    def status(self):
        m, c = self.mrr, self.cfg
        x, y, h = self.odo.pose
        move = self.pilot.move
        target = move.target if move and move.kind == "go" else None
        return {
            "phase": self.phase, "problem": self.problem, "connected": m.connected, "mode": c["run_mode"],
            "mission": c["mission_goal"], "mission_by": self.giver, "purpose": self.purpose if c["own_goals"] else None, "free_roam": FREE_ROAM, "nickname": c["nickname"], "auto_connect": c["auto_connect"],
            "rover": m.info.get("name") or m.rover, "rovers": self.rovers(), "closed": m.closed(), "must_dock": (m.session or {}).get("canLeaveRover") is False,
            "permitted": m.permitted(), "docked": m.docked() if m.rover else None, "battery": m.battery() if m.rover else None,
            "media": m.media, "frame_seq": m.frame_seq, "frame_age": round(time.monotonic() - m.frame_at, 1) if m.frame else None,
            "decision": self.decision, "decisions": self.decisions, "history": [{k: v for k, v in e.items() if k != "pose"} for e in self.history],
            "ai_text": self.ai_text, "wheels": self.pilot.wheels,
            "contacts": sorted(self.contacts.active), "stuck_sensors": sorted(self.contacts.stuck),
            "map": {"pose": [round(x, 2), round(y, 2), round(math.degrees(h), 1)], "trail": self.place.trail[-600:], "target": target,
                    "things": [(n, [(round(a, 2), round(b, 2)) for a, b in pts[::4]]) for n, pts, _ in self.place.things],
                    "known": self.place.known(), "free": [v for c in self.place.floor.free for v in c], "felt": [(*self.place.floor.middle(c), k) for c, (_, k) in self.place.floor.felt.items()],
                    "views": len(self.views.kept), "fixes": list(self.fixes)[-60:],
                    "bumps": [(round(b[0], 2), round(b[1], 2), b[2]) for b in self.place.bumps],
                    "landmarks": {k: (round(v[0], 2), round(v[1], 2)) for k, v in self.place.landmarks.items()}},
            "sensors": m.sensors, "robots": self._roster(), "tally": dict(self.tally),
            "travelled": round(self.odo.travelled, 1), "odometry": self.odo.source,
            "lens": {"hfov": self.lens.hfov, "model": self.lens.model, "measured": self.lens_locked, "height_cm": round(self.lens.height * 100), "tilt": self.lens.pitch, "height_measured": self.floor_locked, "body": self.body},
            "llm": {"recent": [round(v, 1) for v in self.seconds], "state": self.llm.state, "detail": self.llm.detail, "progress": self.llm.progress, "model": self.llm.model,
                    **self.llm.last, "average": round(sum(self.seconds) / len(self.seconds), 2) if self.seconds else None},
            "chat": [{"name": v["name"], "text": v["text"], "mine": v["mine"]} for v in list(m.chat)[-30:]],
            "facts": self.store.facts(40), "photos": self.album.count(), "finds": sum(i["times"] > 1 for i in self.finds.items.values()), "events": list(self.events)[-90:],
        }


def angle_of(pose, bearing):
    return pose[2] + math.radians(bearing)


def resize(jpeg, width, body=None):
    """The model points far more accurately in a larger picture, even an enlarged one.

    Its own bars are blacked out: it took them for robots, people and plushies,
    in 10 of 45 things listed, and in none with them gone.
    """
    with Image.open(io.BytesIO(jpeg)) as im:
        size = width, round(width * im.height / im.width)
        out = io.BytesIO()
        im = im.convert("RGB").resize(size, Image.LANCZOS)
        for line, edge in zip(body or (), (0, size[0])):
            if line:
                rows = [(abs(edge - x * size[0]), y * size[1] / (len(line) - 1)) for y, x in enumerate(line)]
                ImageDraw.Draw(im).polygon([(edge, 0), *rows, (edge, size[1])], fill="black")
        im.save(out, "JPEG", quality=90)
    return out.getvalue()
