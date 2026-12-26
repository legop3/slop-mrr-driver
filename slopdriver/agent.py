"""The driving loop: look, ask the model, do exactly what it said, tell it what happened."""
import asyncio
import contextlib
import io
import json
import logging
import math
import os
import pathlib
import re
import time
from collections import deque

from PIL import Image, ImageDraw

from . import brain, photos
from .geometry import Lens, blocked_after, fit_lens
from .llm import LLM
from .mrr import MRR
from .pilot import Move, Pilot
from .store import FREE_ROAM
from .world import LIGHTS, Contacts, Odometry, Place, direction

log = logging.getLogger("agent")
LETTERS = "ABCDEFGH"
COMMON = set("find near next stop drive beside with that this then from your look goto where there back into over what please until them they have right left".split())


class Agent:
    def __init__(self, store, http, data_dir):
        self.store, self.http = store, http
        self.events = deque(maxlen=120)
        self.llm = LLM(data_dir, store.settings["model"])
        self.llm.http = http
        self.mrr = MRR(store.settings, store.identity, http, self.event)
        self.odo, self.contacts, self.place = Odometry(), Contacts(), Place()
        self.pilot = Pilot(self.odo, self.contacts, self.place, self.mrr.drive, self.mrr.blocked)
        self.pilot.near = self._near
        self.mrr.on_sensors = self._sensors
        self.mrr.on_permission_lost = self._permission_lost
        self.phase, self.problem = "starting", ""
        self.history = deque(maxlen=7)
        self.decision, self.decisions, self.ai_frame, self.ai_text = None, 0, None, ""
        self.scan = None                      # {letter: (jpeg, world heading)}
        self.looked = deque(maxlen=20)
        self.lens = Lens()
        self.lens_votes = deque(maxlen=9)
        self.chat_read, self.last_said, self.said = 0, time.monotonic(), deque(maxlen=12)
        self.last_photo = -99
        self.sights = deque(maxlen=60)        # what it reported seeing, for finding a name
        self.request_read, self.mission_since = 0, time.monotonic()
        self.name_from = 15
        self.lens_locked, self.lens_tries = False, 0
        self.hints, self.hint_from, self.hint_read = deque(maxlen=4), {}, 0
        self.talking_until = self.busy_since = 0
        self.left_dock_at = None
        self.seconds, self.latency = deque(maxlen=50), 2.5
        self.epoch = 0                        # bumped whenever pending decisions become void
        self.tasks, self.camera_task = [], None
        # Set RECORD_DIR to keep every picture, prompt and answer for study.
        self.record_dir = pathlib.Path(os.environ["RECORD_DIR"]) if os.getenv("RECORD_DIR") else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cfg(self):
        return self.store.settings

    def event(self, kind, **body):
        self.events.append({"ts": time.time(), "kind": kind, **body})
        self.store.log(kind, body)
        log.info("%s %s", kind, json.dumps(body, ensure_ascii=False, default=str)[:400])

    def _sensors(self, s):
        self.odo.update(s)
        self.contacts.update(s, self.odo.travelled)
        self.place.step(self.odo.pose)

    def _near(self):
        front = [self.mrr.sensors.get(k) for side, k in LIGHTS if side.startswith("front")]
        return any(type(v) in (int, float) and v > 250 for v in front)

    async def _permission_lost(self):
        if self.pilot.moving:
            await self.pilot.halt("stopped: not your turn to drive")

    # ---- lifecycle ---------------------------------------------------------
    def start(self):
        self.apply_settings()
        self.tasks = [asyncio.create_task(t) for t in (self.llm.run(), self.pilot.run(), self._connection(), self._drive())]

    async def stop(self):
        with contextlib.suppress(Exception):
            await self.void("driver shut down")
            await self.mrr.disconnect()
        for t in self.tasks + ([self.camera_task] if self.camera_task else []):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def apply_settings(self):
        c = self.cfg
        self.mrr.settings = c
        self.odo.wheel_base = c["wheel_base_mm"] / 1000
        self.lens = Lens(self.lens.hfov, self.lens.model, c["camera_height_cm"] / 100, self.lens.pitch)
        self.llm.use(c["model"])

    def new_mission(self, text, giver=""):
        """Start, replace or (empty text) end the mission, and drop what belonged to the old one."""
        self.store.put("mission_by", giver if text.strip() else "")
        self.mission_since, self.hint_read = time.monotonic(), self.mrr.chat_seq
        self.store.save({"mission_goal": text.strip()[:400]})
        self.hints.clear()
        self.hint_from = {}
        self.history.clear()
        self.place.landmarks.pop(brain.GOAL, None)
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
        if not fresh or not (self.cfg["chat_missions"] or self.cfg["own_name"]):
            return
        m = fresh[-1]
        d = json.loads(await self.llm.see(brain.REQUEST, brain.request(m["name"], m["text"], mission, self.cfg["nickname"]), [], brain.REQUEST_SCHEMA, 170, .1))
        if d["kind"] == "rename":
            await self._choose_name(f"{m['name']} said: {m['text']}")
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
        """Connect, get a rover, keep the camera running."""
        delay, retry_at, asked_at = 2, 0, 0
        while True:
            await asyncio.sleep(.5)
            now = time.monotonic()
            try:
                if not self.cfg["auto_connect"] or not self.cfg["mrr_url"]:
                    if self.mrr.connected:
                        await self.void("disconnected")
                        await self.mrr.disconnect()
                    continue
                if not self.mrr.connected:
                    if now < retry_at:
                        continue
                    self.mrr.rover = None
                    await self.void("connection lost")
                    retry_at, delay = now + delay, min(60, delay * 2)
                    await self.mrr.connect()
                    delay = 2
                    continue
                if self.mrr.session is None:
                    continue
                given, want = self.mrr.assigned, self.cfg["rover"]
                if given != self.mrr.rover:
                    await self._attach(given)
                if (not given or want and given != want) and now - asked_at > 6:
                    options = [str(r["id"]) for r in self.mrr.candidates()]
                    pick = want if want in options else None if given else next(iter(options), None)
                    if pick:
                        asked_at = now
                        await self.mrr.request_rover(pick)
                        await self.mrr.sio.emit("session:resync")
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
        self.mrr.rover = rid
        self._new_place()
        if rid:
            saved = json.loads(self.store.get("lens:" + rid) or "null")
            self.lens_votes.clear()
            self.lens_locked = bool(saved and saved[2:])
            self.lens = Lens(*(saved or (110, "pinhole"))[:2], self.cfg["camera_height_cm"] / 100)
            self.camera_task = asyncio.create_task(self.mrr.camera(rid))
            self.event("rover", text=f"Driving {self.mrr.info.get('name') or rid}")

    def _new_place(self):
        self.odo.reset()
        self.contacts.__init__()
        self.place.clear()
        self.history.clear()
        self.looked = deque(maxlen=20)        # where it has spun around already
        self.scan = None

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
        if self.scan:
            return ["face"]
        if not self.contacts.bump and not self.contacts.cliff:
            acts += ["approach", "go"]
        last = [h["did"].split()[0] for h in self.history]
        # Straight after backing off a bump, turn before driving again.
        results = [h["result"] for h in self.history]
        if len(last) > 1 and last[-1] == "back_up" and "bumped" in results[-2]:
            acts = [a for a in acts if a not in ("approach", "go")]
        # Turning again straight after a turn is where it starts to spin in
        # circles. Driving, or a proper look around, gets it further.
        if not (last and last[-1] in ("turn_left", "turn_right", "face")):
            acts += ["turn_left", "turn_right"]
        acts.append("back_up")
        # A full spin takes about ten seconds and shows the same things from the same spot.
        here = self.odo.pose[:2]
        if not (last and last[-1] in ("look_around", "face")) and not (
                {"go", "turn_left"} <= set(acts) and any(math.dist(p, here) < 1.2 for p in self.looked)):
            acts.append("look_around")
        acts.append("wait")
        asked = self.cfg["mission_goal"] + " ".join(c["text"] for c in self.mrr.chat if not c["mine"] and c["seq"] > self.mrr.chat_seq - 4)
        if not tried and (b["low"] or b["critical"] or "dock" in asked.lower()):
            acts.append("dock")
        if (m.info.get("headlight") or {}).get("enabled"):
            acts.append("headlight")
        # After a rejected "done" it has to do something first.
        if self.cfg["mission_goal"] and not (last and last[-1] == "done"):
            acts.append("done")
        return acts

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

    def _situation(self, pose, views, seen=None):
        m, out, extra = self.mrr, [], []
        # On the dock the bumper and floor sensors press against the dock itself.
        if self.contacts.bump and not m.docked():
            out.append(f"Your bumper is pressed on the {self.contacts.bump} RIGHT NOW: something is touching you. back_up first.")
        if self.contacts.cliff and not m.docked():
            out.append("A floor sensor sees a drop-off at your front edge. back_up first.")
        near = {}
        for side, key in LIGHTS:
            v = m.sensors.get(key)
            if type(v) in (int, float) and v > 250:
                near[side] = max(v, near.get(side, 0))
        if near:
            out.append("Touchless bumper senses something very close: " +
                       ", ".join(f"{k} ({'almost touching' if v > 1200 else 'near'})" for k, v in near.items()) + ".")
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
        half = round(min(self.lens.hfov, 150) / 2 / 5) * 5
        extra.append(f"The edges of the picture are {half} degrees left and right of straight ahead.")
        h = list(self.history)
        if len(h) >= 5 and "pose" in h[-5] and math.dist(h[-5]["pose"], pose[:2]) < .25 and not m.docked():
            extra.append("You have been in the same spot for your last 5 actions. Do something different now.")
        if "look_around" in self.actions() and all(math.dist(p, pose[:2]) > 2 for p in self.looked):
            extra.append("You have not used look_around in this area yet.")
        if views:
            # Choosing between views is about the pictures. History only makes it see what it hoped for.
            return brain.situation(mission=self.cfg["mission_goal"], name=self.cfg["nickname"], history=[], facts=[], chat=[],
                                   hints=list(self.hints), sensors=out, place=self.place.describe(pose), battery="", views=views)
        self.chat_seen = m.chat_seq
        return brain.situation(
            mission=self.cfg["mission_goal"], name=self.cfg["nickname"], history=h, facts=self.store.facts(6),
            chat=self._chat(), sensors=out, place=self.place.describe(pose), battery=battery, extra=extra, seen=seen, hints=list(self.hints), giver=self.giver)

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
                await self._take_requests()
                await self._maybe_choose_name()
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
        if not m.connected or m.session is None:
            return "Connecting to MRR"
        if self.cfg["run_mode"] == "paused":
            return "Paused"
        if not m.rover:
            return "Waiting for a rover"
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
        if self.history:
            lines.append("Last thing you did: " + self.history[-1]["did"] + " -> " + self.history[-1]["result"])
        if self.store.facts():
            lines.append("You remember: " + " | ".join(self.store.facts()))
        lines += ["Chat:"] + [("NEW " if c["new"] else "") + f"{c['name']}: {c['text']}" for c in self._chat()]
        self.chat_read = upto
        d = json.loads(await self.llm.see(brain.CHAT_SYSTEM, "\n".join(lines), [], brain.CHAT_SCHEMA, 140, .5))
        if d.get("remember"):
            self.store.remember(d["remember"])
        await self._say(d.get("say"), True)

    async def _say(self, text, replying, photo=None):
        """Send a chat message, with a picture (JPEG bytes) if there is one to share."""
        text = " ".join(re.sub(r"https?://\S+", "", str(text or "")).split())[:220]
        key = text.casefold()
        gap = 6 if replying else 240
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
        except Exception as e:
            self.event("error", text="Chat failed: " + str(e)[:120])

    async def _share(self, jpeg):
        """A public link to the picture, or "" when there is none: chat goes out either way."""
        if not jpeg or not self.cfg["photos"] or time.monotonic() - self.last_photo < 45:
            return ""
        self.last_photo = time.monotonic()
        try:
            return await photos.upload(self.http, await asyncio.to_thread(resize, jpeg, 960))
        except Exception as e:
            self.event("error", text="Picture not shared: " + (str(e) or type(e).__name__)[:120])
            return ""

    async def _decide(self):
        epoch, actions, scan = self.epoch, self.actions(), self.scan
        self._heard()
        headings = {k: h for k, (_, h) in scan.items()} if scan else {}
        jpeg = self.mrr.frame
        # The picture is slightly old; use the pose from when it was taken, so a
        # target picked while rolling still lands on the right spot.
        pose = self.odo.pose if scan else self.odo.at(self.mrr.frame_at - .15)
        views = [f"{k} = {direction(math.degrees(h - pose[2]))}" for k, h in headings.items()] if scan else None
        pictures = [(f"VIEW {caption}:", scan[k][0]) for k, caption in zip(scan, views)] if scan else [("", await asyncio.to_thread(resize, jpeg, 960))]
        if scan:
            jpeg = await asyncio.to_thread(contact_sheet, scan)     # for people to look at
        rolling, began, seen = self.pilot.move, time.monotonic(), None
        self.phase = "Driving and thinking" if rolling else "Thinking"
        if self.cfg["mission_goal"] and not scan and not self.mrr.docked():
            self.ai_frame = jpeg
            seen = brain.parse_eyes(await self.llm.see(brain.EYES, brain.eyes(self.cfg["mission_goal"]), pictures, brain.EYES_SCHEMA, 120, .2))
            if epoch != self.epoch:
                return
            actions = self.actions()            # it may have hit something meanwhile
        text = self._situation(pose, views, seen)
        self.ai_frame, self.ai_text = jpeg, text
        replying = self._addressed()
        talk = replying or time.monotonic() - self.last_said > 240
        shape = brain.schema(actions, list(headings), seen and seen["goal_in_view"], talk, self.cfg["photos"])
        answer = await self.llm.see(brain.SYSTEM, text, pictures, shape, 340 if scan else 230)
        d = brain.parse(answer, actions, list(headings), seen)
        if self.record_dir:
            name = f"{time.strftime('%H%M%S')}-{self.decisions:04}"
            (self.record_dir / (name + ".jpg")).write_bytes(jpeg)
            (self.record_dir / (name + ".txt")).write_text(text + "\n\n" + json.dumps(d))
        self.sights.append(d["see"][:120])
        took = time.monotonic() - began
        self.seconds.append(took)
        self.latency += .3 * (took - self.latency)
        if epoch != self.epoch:
            return
        self.scan = None
        if not scan:
            self.place.looked(pose)
        self.decision, self.decisions = {**d, "did": brain.describe_action(d)}, self.decisions + 1
        self.chat_read = self.chat_seen
        if self.history and not scan:
            self.history[-1]["saw"] = seen["things"] if seen else ""
        if self.cfg["run_mode"] == "observe":
            self._record(d, "not carried out: observe mode", pose)
            await asyncio.sleep(2)
            return
        if d["say"]:
            asyncio.create_task(self._say(d["say"], replying, jpeg if d["photo"] else None))
        if rolling and rolling.done.is_set() and not rolling.ok:
            # It hit something while the model was thinking. The answer was
            # based on a picture from before that, so throw it away and look again.
            return
        await self._act(d, pose, headings, epoch)

    def _record(self, d, result, pose=None):
        pose = pose or self.odo.pose
        entry = {"did": brain.describe_action(d), "result": result, "plan": d["plan"], "pose": (pose[0], pose[1])}
        self.history.append(entry)
        self.event("decision", see=d["see"], plan=d["plan"], did=entry["did"], result=result,
                   seconds=round(self.seconds[-1], 2) if self.seconds else None)
        return entry

    async def _move(self, d, move):
        """Start a move and stay until it ends, or is nearly over and it's time to look ahead."""
        if move.kind == "turn" and not self.lens_locked and self.lens_tries < 20 and abs(move.heading - self.odo.heading) > math.radians(45):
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
        settled = move.kind != "go"
        self.pilot.cruise = self._cruise()
        self.pilot.start(move)
        entry = self._record(d, "still moving", self.odo.pose)
        self.phase = {"go": "Driving", "turn": "Turning", "back": "Backing up"}[move.kind]

        async def finish():
            await move.done.wait()
            entry["result"] = self._outcome(move)
            if move.ok and d.get("short"):
                entry["result"] += f"; stopped before {d['short']}, which was in the way"
            self.event("result", did=entry["did"], result=entry["result"])
        task = asyncio.create_task(finish())
        while not move.done.is_set():
            if not settled and self.pilot.eta() < self.latency * 1.15 and self.odo.source != "none":
                return      # keep rolling; the next decision starts now
            await asyncio.sleep(.04)
        await task
        if settled:
            await self._settle()
            if move.kind == "turn" and before and self.mrr.frame:
                await self._learn_lens(before, self.mrr.frame, math.degrees(self.odo.heading - before_heading))

    async def _settle(self):
        """Wait for a picture taken after the rover came to rest."""
        seq = self.mrr.frame_seq
        await asyncio.sleep(.3)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._fresh_frame(seq + 1), 1.5)

    async def _fresh_frame(self, seq):
        while self.mrr.frame_seq <= seq:
            await asyncio.sleep(.04)

    def _cruise(self):
        limit = self.mrr.info.get("maxWheelSpeed")
        return min(self.cfg["speed"], limit) if type(limit) in (int, float) and limit > 0 else self.cfg["speed"]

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
        return text if m.ok else text + ", then " + m.result

    async def _act(self, d, pose, headings, epoch):
        a = d["act"]
        if a in ("go", "approach"):
            bearing, dist = self.lens.floor_point(d["x"] / 1000, d["y"] / 1000, self._aspect())
            if a == "approach":
                # Remember where the thing itself is, so it can be found again after a detour.
                guess = min(dist, 5)
                self.place.landmark(d["to"], pose[0] + guess * math.cos(angle_of(pose, bearing)),
                                    pose[1] + guess * math.sin(angle_of(pose, bearing)))
            if a == "go" and "box" in d:
                gap = blocked_after(self.lens, [v / 1000 for v in d["box"]], (d["x"] / 1000, d["y"] / 1000), self._aspect())
                thing = d["obstacle"] or "something"
                if gap < .7:
                    if self.pilot.moving:
                        await self.pilot.halt("you chose to stop")
                    self._record(d, f"not driven: {thing} is in the way there, you are too wide to pass. Pick a spot much farther from {thing}, or turn")
                    return
                if gap - .3 < min(dist, brain.MAX_LEG):
                    # Use the open floor there is, and stop before the thing.
                    dist, d["short"] = gap - .3, thing
            # A thing pointed at above the floor line is far or tall: head for it, then look again.
            far = min(dist, brain.MAX_LEG if a == "go" or dist < 4 else 1.5)
            # Camera sits ahead of the wheels, so the spot is that much farther from the centre.
            angle, front = angle_of(pose, bearing), .14
            x = pose[0] + front * math.cos(pose[2]) + far * math.cos(angle)
            y = pose[1] + front * math.sin(pose[2]) + far * math.sin(angle)
            if dist > .3:
                # Stop with the robot's nose, not its centre, at the spot.
                short = .25 if a == "approach" else .17
                x, y = x - short * math.cos(angle), y - short * math.sin(angle)
            if self.place.in_the_way(self.odo.pose, (x, y)):
                if self.pilot.moving:
                    await self.pilot.halt("you chose to stop")
                self._record(d, "not driven: that line goes straight back into what you just hit. Turn well away or pick a spot far to the side")
                return
            await self._move(d, Move("go", target=(x, y), label=d["to"]))
        elif a in ("turn_left", "turn_right"):
            deg = d["degrees"] * (1 if a == "turn_left" else -1)
            await self._move(d, Move("turn", heading=pose[2] + math.radians(deg)))
        elif a == "face":
            want = headings[d["view"]]
            here = self.odo.heading
            await self._move(d, Move("turn", heading=here + math.remainder(want - here, math.tau)))
        elif a == "back_up":
            await self._move(d, Move("back", distance=d["cm"] / 100))
        elif a == "look_around":
            await self._look_around(d, epoch)
        else:
            if self.pilot.moving and a != "headlight":
                await self.pilot.halt("you chose to stop")
            await self._other(d)

    async def _look_around(self, d, epoch):
        """One full spin, photographing each direction."""
        n = max(4, min(8, math.ceil(360 / (min(self.lens.hfov, 110) * .8))))
        width = 640 if n <= 5 else 480        # all of them have to fit in the model's context
        shots, start = [], self.odo.heading
        entry = self._record(d, "spinning")
        for i in range(n):
            if i:
                move = self.pilot.start(Move("turn", heading=start + math.tau * i / n))
                await move.done.wait()
                if not move.ok:
                    entry["result"] = "spin interrupted: " + move.result
                    return
                await self._settle()
            if epoch != self.epoch:
                return
            shots.append((await asyncio.to_thread(resize, self.mrr.frame, width), self.odo.heading))
        entry["result"] = "saw every direction"
        self.looked.append(self.odo.pose[:2])
        for _, h in shots:
            self.place.looked((*self.odo.pose[:2], h))
        self.scan = dict(zip(LETTERS, shots))

    async def _other(self, d):
        a, m = d["act"], self.mrr
        result = "done"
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
            elif a == "headlight":
                await m.command("headlight", {"headlight": {"action": "on" if d["on"] else "off"}})
            elif a == "done":
                verdict = await self._check_done()
                if verdict:
                    result = "not finished: " + verdict
                    self.place.landmarks.pop(brain.GOAL, None)
                else:
                    self._record(d, "mission finished")
                    finished = self.cfg["mission_goal"]
                    self.new_mission("")
                    await self._say("Done: " + finished, True, self.mrr.frame)
                    return
        except Exception as e:
            result = "failed: " + (str(e) or type(e).__name__)[:100]
        self._record(d, result)

    async def _check_done(self):
        """Empty if a fresh look agrees the mission is finished, else what it saw instead."""
        if self.mrr.docked():
            return ""
        await self._settle()
        picture = await asyncio.to_thread(resize, self.mrr.frame, 960)
        d = json.loads(await self.llm.see(brain.EYES, brain.check(self.cfg["mission_goal"], list(self.hints)),
                                          [("", picture)], brain.CHECK_SCHEMA, 80, .1))
        if not d["is_goal"]:
            return f"a second look shows {d['main_thing']}, not what the mission asks for. Keep looking"
        return "" if d["close"] else "it is in sight but you are not next to it yet"

    # ---- lens --------------------------------------------------------------
    def _aspect(self):
        with Image.open(io.BytesIO(self.mrr.frame)) as im:
            return im.width / im.height

    async def _learn_lens(self, before, after, turned):
        if self.lens_locked:
            return
        fit = await asyncio.to_thread(fit_lens, before, after, turned)
        if not fit:
            return
        self.lens_votes.append(fit[:2])
        agreed = agree(self.lens_votes)
        if agreed:
            # Settled: a lens does not change, and later outliers only do harm.
            self.lens_locked = True
            self.lens = Lens(*agreed, self.lens.height, self.lens.pitch)
            self.store.put("lens:" + self.mrr.rover, json.dumps([*agreed, True]))
            self.event("camera", text=f"Measured camera: {agreed[0]} degrees wide, {agreed[1]}")

    # ---- dashboard ---------------------------------------------------------
    def status(self):
        m, c = self.mrr, self.cfg
        x, y, h = self.odo.pose
        move = self.pilot.move
        target = move.target if move and move.kind == "go" else None
        return {
            "phase": self.phase, "problem": self.problem, "connected": m.connected, "mode": c["run_mode"],
            "mission": c["mission_goal"], "mission_by": self.giver, "free_roam": FREE_ROAM, "nickname": c["nickname"], "auto_connect": c["auto_connect"],
            "rover": m.info.get("name") or m.rover, "rovers": [{"id": r.get("id"), "name": r.get("name")} for r in m.roster],
            "permitted": m.permitted(), "docked": m.docked() if m.rover else None, "battery": m.battery() if m.rover else None,
            "media": m.media, "frame_seq": m.frame_seq, "frame_age": round(time.monotonic() - m.frame_at, 1) if m.frame else None,
            "decision": self.decision, "decisions": self.decisions, "history": [{k: v for k, v in e.items() if k != "pose"} for e in self.history],
            "ai_text": self.ai_text, "wheels": self.pilot.wheels,
            "contacts": sorted(self.contacts.active), "stuck_sensors": sorted(self.contacts.stuck),
            "map": {"pose": [round(x, 2), round(y, 2), round(math.degrees(h), 1)], "trail": self.place.trail[-600:], "target": target,
                    "bumps": [(round(b[0], 2), round(b[1], 2), b[2]) for b in self.place.bumps],
                    "landmarks": {k: (round(v[0], 2), round(v[1], 2)) for k, v in self.place.landmarks.items()}},
            "travelled": round(self.odo.travelled, 1), "odometry": self.odo.source,
            "lens": {"hfov": self.lens.hfov, "model": self.lens.model, "measured": self.lens_locked},
            "llm": {"state": self.llm.state, "detail": self.llm.detail, "progress": self.llm.progress, "model": self.llm.model,
                    **self.llm.last, "average": round(sum(self.seconds) / len(self.seconds), 2) if self.seconds else None},
            "chat": [{"name": v["name"], "text": v["text"], "mine": v["mine"]} for v in list(m.chat)[-30:]],
            "facts": self.store.facts(40), "events": list(self.events)[-60:],
        }


def agree(votes, need=4, spread=8):
    """The lens that enough measurements land on, or None while they still disagree."""
    best = max(([v for v in votes if v[1] == model and abs(v[0] - fov) <= spread] for fov, model in votes), key=len, default=[])
    return sorted(best)[len(best) // 2] if len(best) >= need else None


def angle_of(pose, bearing):
    return pose[2] + math.radians(bearing)


def resize(jpeg, width):
    """The model points far more accurately in a larger picture, even an enlarged one."""
    with Image.open(io.BytesIO(jpeg)) as im:
        size = width, round(width * im.height / im.width)
        out = io.BytesIO()
        im.convert("RGB").resize(size, Image.LANCZOS).save(out, "JPEG", quality=90)
    return out.getvalue()


def contact_sheet(scan):
    """All directions in one labelled picture, for the dashboard."""
    cols = 4 if len(scan) > 6 else 3 if len(scan) > 4 else 2
    cells = []
    for data, _ in scan.values():
        with Image.open(io.BytesIO(data)) as im:
            im.thumbnail((400, 300))
            cells.append(im.convert("RGB"))
    w, h = cells[0].size
    rows = math.ceil(len(cells) / cols)
    sheet = Image.new("RGB", (cols * w, rows * (h + 22)), (15, 15, 20))
    pen = ImageDraw.Draw(sheet)
    for i, im in enumerate(cells):
        x, y = i % cols * w, i // cols * (h + 22)
        sheet.paste(im, (x, y + 22))
        pen.text((x + 6, y + 1), "VIEW " + LETTERS[i], fill="white", font_size=18)
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=85)
    return out.getvalue()
