import asyncio
import io
import json
import math
import re
import time

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from slopdriver import brain, photos
from slopdriver.agent import Agent, resize
from slopdriver.llm import LLM, partial
from slopdriver.pilot import Move
from slopdriver.store import Store
from slopdriver.web import make_app


def picture(w=640, h=360):
    out = io.BytesIO()
    Image.new("RGB", (w, h)).save(out, "JPEG")
    return out.getvalue()


@pytest.fixture
def agent(tmp_path):
    a = Agent(Store(tmp_path / "t.sqlite"), None, tmp_path)
    a.mrr.live_state = {"docked": False, "drivingMode": True}
    return a


def did(agent, *actions):
    agent.history.clear()
    agent.history.extend({"did": a, "result": "", "plan": ""} for a in actions)
    return agent.actions()


def test_normal_choices(agent):
    assert {"approach", "go", "turn_left", "turn_right", "back_up"} <= set(did(agent))


def test_two_turns_are_enough_then_it_drives(agent):
    assert "turn_left" in did(agent, "turn_right 90")
    acts = did(agent, "turn_right 90", "turn_to: couch")
    assert "turn_left" not in acts and "turn_right" not in acts and "go" in acts
    agent.contacts.active = {"bumpLeft"}
    assert "turn_left" in did(agent, "turn_right 90", "turn_right 90")


def test_bumped_rover_cannot_choose_forward(agent):
    agent.contacts.active = {"bumpLeft"}
    acts = did(agent, "go: floor")
    assert "go" not in acts and "approach" not in acts and "back_up" in acts


def test_there_is_always_a_way_to_move(agent):
    agent.contacts.active = {"bumpLeft"}
    for h in (["turn_left 90"] * 3, ["turn_left 9", "turn_to: couch"]):
        assert "back_up" in did(agent, *h)


def test_docking_is_a_last_resort(agent):
    assert "dock" not in did(agent)
    agent.store.save({"mission_goal": "Park on your dock"})
    assert "dock" in did(agent)
    agent.mrr.live_state["battery"] = {"critical": True}
    assert did(agent) == ["dock"]
    after_failing = did(agent, "dock")
    assert "dock" not in after_failing and "go" in after_failing


def test_docked_rover_can_only_undock_or_wait(agent):
    agent.mrr.live_state = {"docked": True}
    assert agent.actions() == ["undock", "wait"]
    agent.store.save({"mission_goal": "park"})
    assert agent.actions() == ["undock", "wait", "done"]


def test_own_remarks_reach_the_model_only_as_part_of_a_conversation(agent):
    for i, (who, mine) in enumerate([("me", True), ("me", True), ("Ann", False), ("me", True), ("me", True)]):
        agent.mrr.chat.append({"seq": i, "name": who, "text": str(i), "mine": mine})
    assert [c["text"] for c in agent._chat()] == ["2", "3"]


def test_only_answers_chat_that_is_about_it(agent):
    def hears(text):
        agent.mrr.chat_seq += 1
        agent.mrr.chat.append({"seq": agent.mrr.chat_seq, "name": "Ann", "text": text, "mine": False})
        return agent._addressed()
    assert not hears("my inverter is broken")
    assert not hears("the bottom is ok")
    assert hears("hey slopdriver, go left")
    assert hears("no the other left")


def test_pictures(agent):
    assert Image.open(io.BytesIO(resize(picture(), 960))).size == (960, 540)


def test_stopping_also_stops_homing(agent, monkeypatch):
    sent = []

    async def command(kind, data=None):
        sent.append(kind)
    monkeypatch.setattr(agent.mrr, "command", command)
    monkeypatch.setattr(agent.mrr, "permitted", lambda: True)
    asyncio.run(agent.void("stopped by the operator"))
    assert sent == []
    agent.mrr.live_dock = {"phase": "seeking"}
    asyncio.run(agent.void("stopped by the operator"))
    assert sent == ["undock"]


def hear(agent, name, text, **more):
    agent.mrr.chat_seq += 1
    agent.mrr.chat.append({"seq": agent.mrr.chat_seq, "name": name, "text": text, "mine": False, **more})
    agent._heard()


def test_hints_stay_until_the_mission_ends(agent):
    agent.new_mission("find the fish")
    hear(agent, "Ann", "the fish is by the speakers")
    hear(agent, "Ann", "its a plushie")
    hear(agent, "Bob", "my inverter broke")
    hear(agent, "Bob", "how can it not find the fish?")
    hear(agent, "Theater", "Now playing: Fish video", bot=True)
    assert list(agent.hints) == ["Ann: the fish is by the speakers", "Ann: its a plushie"]
    agent.place.landmark("what the mission needs", 1, 1)
    agent.new_mission("")
    assert not agent.hints and not agent.place.landmarks


def answers(agent, monkeypatch, **reply):
    async def see(*_):
        return json.dumps(reply)

    async def settle(*_):
        pass
    monkeypatch.setattr(agent.llm, "see", see)
    monkeypatch.setattr(agent, "_settle", settle)
    agent.mrr.frame = picture()


def test_done_needs_a_second_look_to_agree(agent, monkeypatch):
    agent.new_mission("find the fish")
    d = {"act": "done", "plan": "", "see": ""}
    answers(agent, monkeypatch, main_thing="a toy truck", is_goal=False, close=True, parts=[])
    asyncio.run(agent._other(d))
    assert agent.cfg["mission_goal"] and "toy truck" in agent.history[-1]["result"]
    assert "done" not in agent.actions()
    answers(agent, monkeypatch, main_thing="fish plushie", is_goal=True, close=True, parts=[])
    asyncio.run(agent._other(d))
    assert agent.cfg["mission_goal"] == ""


def test_turns_away_after_backing_off_a_bump(agent):
    did(agent, "go: floor", "back_up 50 cm")
    agent.history[0]["result"] = "drove 0.1 m, then bumped into something on your front"
    acts = agent.actions()
    assert "go" not in acts and "approach" not in acts and "turn_left" in acts


def test_anything_listed_on_the_way_counts(agent):
    agent.mrr.frame = picture(640, 480)
    agent._note_things({"boxes": [("ball", [0, 300, 60, 700]), ("box", [420, 300, 580, 640]), ("pipe", [450, 200, 550, 800])]}, (0, 0, 0))
    way = agent.place.first_on_the_way
    gap, thing = way((0, 0), 0, 2)
    assert thing == "pipe" and gap < .45
    assert way((0, 0), 1.5, 2) is None and way((0, 0), 3.1, 2) is None
    assert way((0, 0), 0, 2, now=time.monotonic() + 60) is None               # forgotten after a while
    assert way((0, 0), 0, 1, skip=(gap, 0)) is None                           # that is what it wants to reach


def test_extras_are_only_offered_when_they_make_sense(agent):
    agent.mrr.rover = "R"
    agent.mrr.session = {"roster": [{"id": "R", "headlight": {"enabled": True}, "laser": {"enabled": True}, "cameraServo": {"enabled": True}}]}
    assert {"look_up", "laser", "push"} <= set(did(agent)) and "headlight" not in did(agent)
    agent.mrr.frame, agent.mrr.frame_seq = picture(), 1                       # black
    agent.store.save({"mission_goal": "switch your light on"})
    assert "headlight" in did(agent) and "headlight" not in did(agent, "headlight on")
    agent.store.save({"mission_goal": ""})
    agent.last_laser = agent.last_up = time.monotonic()
    assert not {"look_up", "laser"} & set(did(agent))
    agent.store.save({"mission_goal": "Shine your laser at the wall"})
    assert "laser" in did(agent)
    assert "push" not in did(agent, "push: ball")


def ask(agent, monkeypatch, text, kind="mission", mission="Find the fish", name="Ann"):
    asked = []

    async def see(*a):
        asked.append(a)
        return json.dumps({"kind": kind, "mission": mission, "say": "on it"})

    async def say(*_):
        pass
    monkeypatch.setattr(agent.llm, "see", see)
    monkeypatch.setattr(agent, "_say", say)
    agent.mrr.chat_seq += 1
    agent.mrr.chat.append({"seq": agent.mrr.chat_seq, "name": name, "text": text, "mine": False})
    asyncio.run(agent._take_requests())
    return bool(asked)


def test_chat_can_give_and_cancel_missions(agent, monkeypatch):
    assert not ask(agent, monkeypatch, "go find the fish")            # not talking to it
    assert ask(agent, monkeypatch, "slop, go find the fish")
    assert agent.cfg["mission_goal"] == "Find the fish" and agent.giver == "Ann"
    agent._heard()
    assert not agent.hints                                            # the request itself is no hint
    ask(agent, monkeypatch, "slop never mind", "cancel")
    assert agent.cfg["mission_goal"] == "" and agent.giver == ""


def test_chat_cannot_replace_the_operators_mission(agent, monkeypatch):
    agent.new_mission("Go to the door")
    ask(agent, monkeypatch, "slop find the fish")
    assert agent.cfg["mission_goal"] == "Go to the door"


def test_chat_missions_can_be_switched_off(agent, monkeypatch):
    agent.store.save({"chat_missions": False})
    ask(agent, monkeypatch, "slop find the fish")
    assert agent.cfg["mission_goal"] == ""


def test_picture_link_goes_out_with_the_message(agent, monkeypatch):
    sent, link = [], "https://litter.catbox.moe/abc123.jpg"

    async def say(text, aloud=False):
        sent.append(text)

    async def upload(http, jpeg):
        return link
    monkeypatch.setattr(agent.mrr, "say", say)
    monkeypatch.setattr("slopdriver.agent.photos.upload", upload)
    agent.last_said = -99
    asyncio.run(agent._say("Look, a fish https://made.up/x.jpg", True, agent._keep(picture(), "a fish")))
    assert sent == ["Look, a fish " + link]


def test_message_still_goes_out_when_the_picture_host_is_down(agent, monkeypatch):
    sent = []

    async def say(text, aloud=False):
        sent.append(text)

    async def upload(http, jpeg):
        raise RuntimeError("down")
    monkeypatch.setattr(agent.mrr, "say", say)
    monkeypatch.setattr("slopdriver.agent.photos.upload", upload)
    agent.last_said = -99
    asyncio.run(agent._say("Look, a fish", True, agent._keep(picture(), "a fish")))
    assert sent == ["Look, a fish"]


def test_photos_are_kept_even_when_no_host_works(agent, monkeypatch):
    async def upload(http, jpeg):
        raise RuntimeError("down")
    sent = []

    async def say(text, aloud=False):
        sent.append(text)
    monkeypatch.setattr(agent.mrr, "say", say)
    monkeypatch.setattr("slopdriver.agent.photos.upload", upload)
    agent.view, agent.last_said = picture(), -99

    async def go():
        await agent._other({"act": "take_photo", "caption": "The blue bean bag", "plan": "", "see": ""})
        await asyncio.sleep(.05)
        async with TestClient(TestServer(make_app(agent))) as client:
            listed = await (await client.get("/api/photos")).json()
            assert await (await client.get(f"/api/photo/{listed[0]['id']}.jpg")).read() == picture()
            assert (await client.get("/api/photo/99.jpg")).status == 404
        return listed
    assert asyncio.run(go())[0]["caption"] == "The blue bean bag" and sent == ["The blue bean bag"]
    assert "take_photo" not in agent.actions() and "blue bean bag" in agent._situation((0, 0, 0)) and agent.history[-1]["result"] == "it is in your album"


def test_it_makes_light_in_the_dark(agent, monkeypatch):
    sent = []

    async def call(event, payload, timeout=5):
        sent.append(payload.get("entityId"))
        return {"success": True}

    async def command(kind, data=None):
        sent.append(kind)

    async def nothing(*_):
        agent.mrr.frame_seq += 1
    monkeypatch.setattr(agent.mrr, "call", call)
    monkeypatch.setattr(agent.mrr, "command", command)
    monkeypatch.setattr(agent, "_settle", nothing)
    monkeypatch.setattr("slopdriver.agent.asyncio.sleep", nothing)
    lamp = {"available": True, "state": "off", "type": "switch"}
    home = {"connected": True, "entities": [{**lamp, "id": "rgb", "name": "RGB", "type": "light", "supportsColor": True}, {**lamp, "id": "desk", "name": "Desk"},
                                            {**lamp, "id": "lit", "name": "Lit", "state": "on"}]}
    agent.mrr.rover, agent.mrr.session = "R", {"permissions": {"activities.control": True}, "homeAssistant": home, "roster": [{"id": "R"}]}
    agent.mrr.frame, agent.mrr.frame_seq = picture(), 1
    asyncio.run(agent._make_light())
    assert sorted(sent) == ["desk", "rgb"]
    asyncio.run(agent._make_light())
    assert len(sent) == 2                                                    # the room lights are not switched on twice
    out = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(out, "JPEG")
    agent.lit_at, agent.mrr.frame, agent.mrr.frame_seq = -9999, out.getvalue(), 99
    asyncio.run(agent._make_light())
    assert len(sent) == 2


def test_the_headlight_goes_off_when_it_is_not_needed(agent, monkeypatch):
    sent, state, clock, room = [], {}, [1000.], [15]

    async def command(kind, data=None):
        state["headlightOn"] = data["headlight"]["action"] == "on"
        sent.append(data["headlight"]["action"])

    async def nothing(*_):
        pass
    monkeypatch.setattr(agent.mrr, "command", command)
    monkeypatch.setattr(agent, "_settle", nothing)
    monkeypatch.setattr("slopdriver.agent.asyncio.sleep", nothing)
    monkeypatch.setattr("slopdriver.agent.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(type(agent), "brightness", property(lambda _: 130 if state.get("headlightOn") else room[0]))
    monkeypatch.setattr(type(agent.mrr), "state", property(lambda _: state))
    agent.mrr.rover, agent.mrr.session = "R", {"roster": [{"id": "R", "headlight": {"enabled": True}}]}

    def after(seconds):
        clock[0] += seconds
        sent.clear()
        asyncio.run(agent._headlight())
        return list(sent)
    assert after(5) == [] and after(5) == ["on"]                # not for a single dark picture
    assert after(10) == [] and after(25) == ["off", "on"]       # a moment without it shows that it is still dark
    assert after(35) == [] and after(30) == ["off", "on"]       # it looks less often after that
    room[0] = 40                                                # close to something in a lit room
    assert after(200) == ["off"] and after(5) == after(5) == []
    state["headlightOn"] = True                                 # someone else left it on
    assert after(1) == ["off"]
    room[0] = 15
    after(5), after(5)
    state["docked"] = True
    assert after(1) == ["off"] and after(60) == after(60) == []


@pytest.mark.parametrize("kind", ["go", "turn"])
@pytest.mark.parametrize("really", [True, False])
def test_the_camera_notices_when_only_the_wheels_move(agent, kind, really):
    noise = np.random.default_rng(1)
    room = np.asarray(Image.fromarray(noise.integers(0, 255, (60, 200), np.uint8)).resize((1600, 480), Image.BICUBIC), float)

    def view(shift):
        out = io.BytesIO()
        Image.fromarray((room[:, shift:shift + 640] * .8 + 30 + noise.normal(0, 3, (480, 640))).clip(0, 255).astype(np.uint8)).save(out, "JPEG")
        return out.getvalue()

    async def go():
        move = agent.pilot.start(Move(kind, target=(2, 0), heading=2))
        for i in range(12):
            agent.odo.move(*((.03, 0) if kind == "go" else (0, .07)))
            agent.place.step(agent.odo.pose)
            agent.odo.history[-1] = (0, agent.odo.pose)                     # long enough ago for the video
            agent.mrr.set_frame(view(i * 30 if really else 0))
            await agent._check_motion()
            if move.done.is_set():
                break
        return move
    move = asyncio.run(go())
    if really:
        assert agent.pilot.move is move
    else:
        assert "stuck" in move.result and math.dist(agent.odo.pose[:2], (0, 0)) < .2 and agent.odo.heading < .4
        assert len(agent.place.bumps) == (kind == "go")


def test_a_mission_for_one_photo_ends_with_it(agent, monkeypatch):
    said = script(agent, monkeypatch)
    agent.view = picture()
    for mission, left in (("Take a photo of the couch", ""), ("Take photos of all couches", "Take photos of all couches")):
        agent.new_mission(mission)
        asyncio.run(agent._other({"act": "take_photo", "caption": "The couch", "plan": "", "see": ""}))
        assert agent.cfg["mission_goal"] == left
    assert said[0] == "The couch" and agent.album.count() == 2


def test_a_broken_picture_host_is_skipped_for_a_while(monkeypatch):
    tried = []

    async def one(http, host, jpeg):
        tried.append(host)
        if host == "envs.sh":
            raise RuntimeError("500")
        return "https://x.catbox.moe/a.jpg"
    monkeypatch.setattr(photos, "_upload", one)
    monkeypatch.setattr(photos, "resting", {})
    for _ in range(2):
        assert asyncio.run(photos.upload(None, b"")).endswith(".jpg")
    assert tried == ["envs.sh", "litterbox", "litterbox"]
    assert photos.LINK.search('{"url":"https://i.desu.si/HUFYStFe.jpg"}') and not photos.LINK.search("https://elsewhere.example/a.jpg")


def choose(agent, monkeypatch, name, wish="", **reply):
    said = []

    async def see(*_):
        return json.dumps({"idea": "a whale", "name": name, "say": "Call me something"})

    async def rename(n):
        return n

    async def say(text, *_):
        said.append(text)
    monkeypatch.setattr(agent.llm, "see", see)
    monkeypatch.setattr(agent.mrr, "rename", rename)
    monkeypatch.setattr(agent, "_say", say)
    asyncio.run(agent._choose_name(wish))
    return said


def test_it_names_itself_and_keeps_the_name(agent, monkeypatch, tmp_path):
    assert choose(agent, monkeypatch, "Blubber") == ["I'm Blubber now"]
    assert Store(tmp_path / "t.sqlite").settings["nickname"] == "Blubber"
    assert agent._names().search("hey blubber") and agent._names().search("hey slop")
    choose(agent, monkeypatch, "Other", wish="Ann said: rename")        # too soon
    assert agent.cfg["nickname"] == "Blubber"


def test_it_cannot_take_a_name_that_is_taken_or_odd(agent, monkeypatch):
    agent.mrr.session = {"users": [{"nickname": "Candy"}], "roster": [{"id": "Splat"}]}
    for bad in ("candy", "Splat", "SlopDriver", "x", "http://a.b", "123"):
        choose(agent, monkeypatch, bad)
        assert agent.cfg["nickname"] == "SlopDriver"


def test_it_leaves_the_name_alone_when_switched_off(agent, monkeypatch):
    agent.store.save({"own_name": False})
    choose(agent, monkeypatch, "Blubber")
    assert agent.cfg["nickname"] == "SlopDriver"


def test_refusal_says_where_there_is_room(agent):
    agent.mrr.frame = picture(640, 480)
    d = {"y": 620, "boxes": [("sofa", [0, 100, 520, 640])]}
    agent._note_things(d, (0, 0, 0))
    a, b = map(int, re.search(r"room for you at x (\d+) to (\d+)", agent._room(d, (0, 0, 0))).groups())
    assert 550 <= a <= 850 and b == 900
    agent._note_things({"boxes": [("wall", [0, 100, 1000, 700])]}, (0, 0, 0))
    assert "turn" in agent._room(d, (0, 0, 0)) and " x " not in agent._room(d, (0, 0, 0))


def test_it_knows_who_the_other_robots_are(agent):
    agent.mrr.rover = "WALL-E"
    agent.mrr.session = {"users": [{"nickname": "Ann", "roverId": "Freaky"}, {"nickname": "Bob"}],
                         "roster": [{"id": "WALL-E", "color": "#FFF94F"}, {"id": "Freaky", "color": "#E303FC"}, {"id": "Splat", "docking": {"phase": "charging"}}]}
    text = agent._robots()
    assert "You are the yellow robot WALL-E." in text and "Freaky (purple, driven by Ann); Splat (on its dock)" in text


def test_no_going_forward_where_nothing_has_room(agent):
    did(agent, "go: floor")
    agent.history[-1]["result"] = "not driven: sofa is in the way there, you are too wide to pass. Nothing ahead has room for you: turn"
    assert not {"go", "approach", "push"} & set(agent.actions()) and "turn_left" in agent.actions()


def test_push_only_with_a_clear_way_to_the_thing(agent, monkeypatch):
    moves = []

    async def move(d, m):
        moves.append(m)
    monkeypatch.setattr(agent, "_move", move)
    agent.mrr.frame = picture(640, 480)
    ball = {"act": "push", "to": "ball", "plan": "", "see": "", "x": 500, "y": 600, "bbox_2d": [450, 400, 550, 600]}
    for boxes, allowed in (([("ball", [450, 400, 550, 600])], 1), ([("shark", [350, 500, 650, 760])], 0)):
        moves.clear()
        agent.place.clear()
        agent._note_things({"boxes": boxes}, (0, 0, 0))
        asyncio.run(agent._act(ball, (0, 0, 0)))
        assert len(moves) == allowed
    assert "shark is in the way" in agent.history[-1]["result"]


def test_using_the_laser_is_the_whole_mission(agent, monkeypatch):
    sent = []

    async def command(kind, data=None):
        sent.append(data["laser"]["action"])

    async def nothing(*_):
        pass
    monkeypatch.setattr(agent.mrr, "command", command)
    monkeypatch.setattr(agent.mrr, "permitted", lambda: True)
    monkeypatch.setattr("slopdriver.agent.asyncio.sleep", nothing)
    monkeypatch.setattr(agent, "_say", nothing)
    agent.new_mission("Shine your laser at the wall")
    asyncio.run(agent._other({"act": "laser", "plan": "", "see": ""}))
    assert sent == ["on", "off"] and agent.cfg["mission_goal"] == "" and not agent.laser_on


FULL = {"id": "R", "laser": {"enabled": True}, "cameraServo": {"enabled": True}, "media": {"audioPlayback": {"enabled": True}}}
MAY = {"rover.use-accessories": True, "rover.sound-horn": True, "rover.play-midi": False}


def script(agent, monkeypatch, *replies):
    """Answers the model gives, in order. Returns what gets said in chat."""
    said, left = [], list(replies)

    async def see(*_):
        return json.dumps(left.pop(0))

    async def say(text, *_):
        said.append(text)
        agent.last_said = time.monotonic()

    async def settle(*_):
        pass
    monkeypatch.setattr(agent.llm, "see", see)
    monkeypatch.setattr(agent, "_say", say)
    monkeypatch.setattr(agent, "_settle", settle)
    agent.mrr.frame, agent.mrr.rover, agent.last_said = picture(), "R", -999
    agent.mrr.session = {"roster": [FULL], "permissions": MAY}
    return said


IDEAS = {"ideas": [{"with": ["find", "note"], "goal": g} for g in ("Lift the sofa up", "Photograph every shelf", "Meet all robots", "Count the plushies")]}


def chosen(n, *problems):
    return {**{f"idea_{i}": {"problem": "", "ok": i not in problems} for i in range(1, 5)}, "choice": n, "why": "fun", "done_when": "all seen", "say": "Off I go"}


def test_it_chooses_a_goal_and_keeps_it(agent, monkeypatch, tmp_path):
    said = script(agent, monkeypatch, IDEAS, chosen(3))
    asyncio.run(agent._maybe_choose_goal())
    assert agent.purpose is None                                # it has seen nothing yet
    agent.sights.extend(["sofa", "ball"] * 6)
    asyncio.run(agent._maybe_choose_goal())
    assert agent.purpose["goal"] == "Meet all robots" and said == ["Off I go"] and agent.cfg["mission_goal"] == ""
    assert Agent(Store(tmp_path / "t.sqlite"), None, tmp_path).purpose["goal"] == "Meet all robots"
    asyncio.run(agent._maybe_choose_goal())                     # has one, so nothing is asked
    assert "new_goal" not in did(agent)
    agent.purpose["since"] -= 700
    assert "new_goal" in did(agent)
    asyncio.run(agent._other({"act": "new_goal", "plan": "", "see": ""}))
    assert agent.purpose is None and "Meet all robots" in agent.store.get("past_goals")


def test_no_goal_is_chosen_during_a_mission(agent, monkeypatch):
    script(agent, monkeypatch)
    agent.new_mission("Go to the door")
    asyncio.run(agent._maybe_choose_goal())
    assert agent.purpose is None


def test_chat_can_suggest_a_goal(agent, monkeypatch):
    script(agent, monkeypatch, {"kind": "goal", "mission": "", "say": ""}, IDEAS, chosen(4))
    agent.mrr.chat_seq += 1
    agent.mrr.chat.append({"seq": agent.mrr.chat_seq, "name": "Ann", "text": "slop count the plushies from now on", "mine": False})
    asyncio.run(agent._take_requests())
    assert agent.purpose["goal"] == "Count the plushies" and agent.cfg["mission_goal"] == ""


def test_tools_depend_on_rover_and_permission(agent, monkeypatch):
    script(agent, monkeypatch)
    acts = did(agent)
    assert {"honk", "dance", "note", "mark"} <= set(acts) and "tune" not in acts and "return_to" not in acts
    agent.place.landmark("workbench", 3, 0)
    assert "return_to" in did(agent)
    agent.used["dance"] = time.monotonic()
    assert "dance" not in did(agent)
    agent.store.save({"sounds": False})
    assert "honk" not in did(agent)


def test_notes_and_places(agent, monkeypatch):
    script(agent, monkeypatch)
    for d in ({"act": "note", "text": "The workbench is beside the green carpet"}, {"act": "mark", "name": "Carpet corner"}):
        asyncio.run(agent._other({"plan": "", "see": "", **d}))
    assert agent.store.facts() == ["The workbench is beside the green carpet"] and "carpet corner" in agent.place.landmarks


def test_only_new_words_from_people_count_as_a_request(agent):
    agent.mrr.rover = "R"
    agent.mrr.session = {"roster": [{"id": "R", "cameraServo": {"enabled": True}}]}
    agent.last_up = time.monotonic()
    agent.mrr.chat.append({"seq": 0, "name": "Reeler", "text": "Drive up", "mine": False, "bot": True})
    assert "look_up" not in did(agent)
    agent.mrr.chat_seq = 1
    agent.mrr.chat.append({"seq": 1, "name": "Ann", "text": "look up please", "mine": False})
    assert "look_up" in did(agent)


def test_only_drives_roombas(agent, monkeypatch):
    m, bat = agent.mrr, {"battery": {"full": 2068}}
    m.session = {"roster": [{"id": "Cozmo"}, {"id": "WALL-E", **bat}, {"id": "Odd", **bat}]}
    assert [r["id"] for r in m.candidates()] == ["WALL-E", "Odd"]
    monkeypatch.setattr(type(m), "connected", True)
    monkeypatch.setattr(m, "permitted", lambda: True)
    monkeypatch.setattr(type(agent.llm), "ready", True)
    agent.store.save({"mrr_url": "https://rover.example"})
    m.rover = "Cozmo"
    assert "Not a Roomba" in agent._why_waiting()
    m.rover = "Odd"
    assert "Not a Roomba" not in agent._why_waiting()
    m.sensors = {"bumpsAndWheelDrops": {}, "lightBumper": {}}                 # no wheel counts
    m.check_senses()
    assert "Not a Roomba" in agent._why_waiting() and [r["id"] for r in m.candidates()] == ["WALL-E"]
    m.rover, m.sensors = "WALL-E", {**m.sensors, "encoderCountsLeft": 0, "encoderCountsRight": 0}
    m.check_senses()
    assert m.roomba("WALL-E")


def test_the_server_picks_the_rover(agent):
    m, bat = agent.mrr, {"battery": {"full": 2068}}
    def session(role="user", **assignment):
        m.session = {"role": role, "assignment": assignment, "roster": [
            {"id": "Cozmo"}, {"id": "Splat", **bat, "turn": {"queue": ["someone"]}}, {"id": "WALL-E", **bat}]}
        return m.wants_another(), m.left_out()
    assert session(roverId="Splat", status="assigned") == (False, False)
    assert session(roverId="Cozmo", status="assigned") == (True, False)
    assert [r["id"] for r in m.candidates()] == ["WALL-E", "Splat"]          # nobody is queueing for WALL-E
    assert session(roverId=None, status="waiting") == (False, False)
    assert session(roverId=None, status=None) == (False, True)               # removed: not queued either
    assert session("admin", roverId=None, status=None) == (True, False)


def test_own_bars_are_blacked_out():
    out = io.BytesIO()
    Image.new("RGB", (640, 480), "white").save(out, "JPEG")
    im = Image.open(io.BytesIO(resize(out.getvalue(), 960, [[.2, .2, .2], None])))
    assert im.getpixel((80, 300))[0] < 20 and im.getpixel((400, 300))[0] > 235 and im.getpixel((950, 300))[0] > 235


def test_same_camera_same_lens(agent):
    def rover(name, top):
        return {"id": name, "cameraServo": {"enabled": True, "pin": 12, "minPulseUs": 1100, "maxPulseUs": 2000, "minAngle": -20, "maxAngle": top}}
    agent.mrr.session = {"roster": [rover("WALL-E", 25), rover("Freaky", 25), rover("Splat", 120), {"id": "Odd"}]}
    agent.store.put("lens:WALL-E", json.dumps([95, "fisheye", True]))
    agent.store.put("lens:Splat", json.dumps([140, "fisheye", True]))
    assert agent._saved_lens("WALL-E") == [95, "fisheye", True]
    agent.mrr.session["roster"].pop(0)                                      # it went offline
    assert agent._saved_lens("Freaky") == [95, "fisheye", True]
    assert agent._saved_lens("Splat")[0] == 140 and agent._saved_lens("Odd") is None


def test_marks_belong_to_the_picture_they_are_shown_on(agent):
    agent._show(b"one")
    agent._mark({"things": [{"label": "couch", "bbox_2d": [1, 2, 3, 4]}]}, {"act": "go", "x": 500, "y": 600})
    first = agent.shown
    agent._show(b"ceiling")
    assert dict(agent.pictures)[first["id"]] == b"one" and first["marks"] == [["couch", [1, 2, 3, 4], ""]] and first["dot"] == [500, 600]
    assert agent.shown["id"] == first["id"] + 1 and not agent.shown["marks"] and agent.shown["dot"] is None


def test_boxes_show_up_while_it_is_still_writing(agent):
    agent._show(b"one")
    agent.llm.calls.append({"system": brain.EYES, "pictures": 1, "began": time.monotonic(), "ended": None,
                            "text": '{"things":[{"label":"red couch","bbox_2d":[10,20,30,40]},{"label":"shoe","bbox_2d":[50,6'})
    now = json.loads(json.dumps(agent.now()))
    assert now["shown"]["marks"] == [["red couch", [10, 20, 30, 40], ""]]
    assert now["calls"][0]["call"] == "look" and now["calls"][0]["stage"] == "writing"


def test_the_live_picture_shows_where_it_is_going(agent):
    assert agent.now()["aim"] == [] and agent.now()["move"] is None
    agent.mrr.set_frame(picture())
    agent.pilot.start(Move("go", target=(2, 0)))
    now = json.loads(json.dumps(agent.now()))
    assert abs(now["aim"][-1][0] - .5) < .01 and .5 < now["aim"][-1][1] < now["aim"][0][1] and now["move"]["left"] == 2
    agent.pilot.start(Move("turn", heading=.5))
    assert agent.now()["aim"][0][0] < .4                                     # left


def test_the_next_picture_waits_until_it_stands_still(agent):
    async def go():
        agent.mrr.set_frame(picture())
        agent.pilot.start(Move("go", target=(2, 0)))
        waiting = asyncio.create_task(agent._settle())
        await asyncio.sleep(.1)
        agent.pilot._finish("done", True)
        for _ in range(4):                                                   # still rolling out
            await asyncio.sleep(.05)
            agent.odo.move(.01, 0)
            agent.mrr.set_frame(picture())
        rolled, seq = agent.odo.moved_at, agent.mrr.frame_seq
        await asyncio.sleep(.3)
        assert not waiting.done()                                            # no picture of the new place yet
        agent.mrr.set_frame(picture())
        await asyncio.wait_for(waiting, 1)
        assert agent.mrr.frame_seq == seq + 1 and agent.mrr.frame_at > rolled + .15
    asyncio.run(go())


def test_stopping_leaves_the_site(agent, monkeypatch):
    left = []

    async def disconnect():
        left.append(1)
        monkeypatch.setattr(type(agent.mrr), "connected", False)

    async def connect():
        left.append("back")
        monkeypatch.setattr(type(agent.mrr), "connected", True)
    monkeypatch.setattr(type(agent.mrr), "connected", True)
    monkeypatch.setattr(agent.mrr, "disconnect", disconnect)
    monkeypatch.setattr(agent.mrr, "connect", connect)
    monkeypatch.setattr(type(agent.llm), "ready", True)
    agent.store.save({"mrr_url": "https://rover.example", "run_mode": "paused"})

    async def go():
        task = asyncio.create_task(agent._connection())
        await asyncio.sleep(1.2)
        assert left == [1] and agent._why_waiting() == "Stopped, not on MRR"
        agent.store.save({"run_mode": "drive"})
        await asyncio.sleep(.7)
        assert left == [1, "back"]
        task.cancel()
    asyncio.run(go())


def test_half_written_answers():
    whole = '{"plan":"go \\"left\\"","act":"go","x":512,"ok":true,"box":[1,22,{"a":"b, c"}]}'
    for i in range(len(whole) + 1):
        d = partial(whole[:i])
        assert set(d) <= {"plan", "act", "x", "ok", "box"} and d.get("x", 512) == 512 and d.get("box", [1])[:1] in ([], [1])
    assert partial(whole) == json.loads(whole) and partial('{"plan":"tur') == {"plan": "tur"} and partial('{"x":51') == {}


async def _stream(tmp_path, *chunks):
    async def reply(request):
        assert (await request.json())["stream"] is True
        r = web.StreamResponse()
        await r.prepare(request)
        for c in chunks:
            await r.write(b"data: " + (c if isinstance(c, bytes) else json.dumps(c).encode()) + b"\n\n")
        return r
    app = web.Application()
    app.router.add_post("/v1/chat/completions", reply)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        llm = LLM(tmp_path, "qwen3.5-4b")
        llm.http, llm.url = http, str(server.make_url("")).rstrip("/")
        return await llm.see("s", "t", [], {"type": "object", "properties": {}}), llm


def _piece(text="", finish=None):
    return {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}


def test_answers_are_streamed(tmp_path):
    end = {"choices": [], "usage": {"prompt_tokens": 7}, "timings": {"predicted_n": 2, "predicted_per_second": 40}}
    text, llm = asyncio.run(_stream(tmp_path, _piece('{"a":'), _piece("1}"), _piece(finish="stop"), end, b"[DONE]"))
    assert text == '{"a":1}' and llm.last["prompt_tokens"] == 7 and llm.calls[-1]["text"] == text and llm.calls[-1]["ended"]
    with pytest.raises(ValueError):
        asyncio.run(_stream(tmp_path, _piece('{"a":'), _piece(finish="length")))
    with pytest.raises(RuntimeError):
        asyncio.run(_stream(tmp_path, _piece('{"a":')))


def test_the_page_gets_pictures_and_doings_pushed(agent):
    async def go():
        agent.mrr.set_frame(picture())
        async with TestClient(TestServer(make_app(agent))) as client:
            async with client.ws_connect("/api/live") as ws:
                assert "calls" in json.loads((await ws.receive()).data) and (await ws.receive()).data == agent.mrr.frame
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await client.ws_connect("/api/live", origin="https://elsewhere.example")
            open_one = await client.ws_connect("/api/live")
            began = time.monotonic()
        assert time.monotonic() - began < 3 and open_one is not None        # an open page does not hold up a restart
    asyncio.run(go())


def test_it_knows_how_long_it_has_been_at_it(agent):
    d = {"act": "go", "to": "stairs", "x": 1, "y": 600, "plan": "", "see": ""}
    for _ in range(12):
        agent._record(d, "not driven: cardboard box is in the way there, you are too wide to pass.")
    text = " ".join(agent._so_far())
    assert "12 actions" in text and "cardboard box 12 times" in text
    agent.new_mission("another")
    assert not agent._so_far()


def test_it_looks_back_at_its_goal_and_ends_it_when_reached(agent, monkeypatch):
    review = lambda verdict: {"achieved": "saw the lights", "missing": "nothing", "verdict": verdict, "say": "That was the ceiling."}
    said = script(agent, monkeypatch, review("carry on"), review("reached"))
    agent.purpose = {"goal": "Look at the ceiling", "why": "fun", "since": time.time() - 400}
    asyncio.run(agent._review_goal())                           # nothing done for it yet, so nothing to judge
    assert "reviewed" not in agent.purpose
    agent._deed("looked up and saw: beams")
    asyncio.run(agent._review_goal())
    assert agent.purpose["reviewed"] and said == []
    agent._deed("looked up and saw: lamps")
    asyncio.run(agent._review_goal())                           # just did
    assert agent.purpose
    agent.purpose["reviewed"] -= 400
    asyncio.run(agent._review_goal())
    assert agent.purpose is None and said == ["That was the ceiling."] and "ceiling" in agent.store.get("past_goals")


def test_things_stay_pinned_to_the_floor_in_the_live_picture(agent):
    agent.mrr.frame, agent.mrr.frame_at = picture(), time.monotonic()
    agent.place.things.append(("box", [(2, .2), (2, 0), (2, -.2)], time.monotonic()))
    (name, left, right), = agent.now()["tags"]
    assert name == "box" and left[0] < .5 < right[0] and .5 < left[1] < 1
    agent.place.things.clear()
    agent.place.things.append(("behind", [(-2, .2), (-2, -.2)], time.monotonic()))
    assert agent.now()["tags"] == []


def test_places_are_known_by_sight_only_with_a_measured_camera(agent, monkeypatch):
    from slopdriver import agent as module
    monkeypatch.setattr(module, "features", lambda *_: "view")
    monkeypatch.setattr(agent.views, "find", lambda *_: [])
    agent.lens_locked, agent.body = False, [None, None]
    assert agent._recognise(b"1") is None
    agent.lens_locked, agent.body = True, None                  # its own bars are the same everywhere
    assert agent._recognise(b"1") is None
    agent.body = [None, None]
    assert agent._recognise(b"1") == ("view", []) and agent._recognise(b"1") is None        # a frozen video
    agent._locate(("view", []), (0, 0, 0))
    assert agent.views.kept
    agent._new_place()                                          # another rover has another camera
    assert not agent.views.kept


def test_the_page_shows_what_the_camera_made_of_its_position(agent, monkeypatch):
    from slopdriver import agent as module
    from test_revisit import LENSES, view
    out = io.BytesIO()
    Image.new("RGB", (64, 48)).save(out, "JPEG")
    picture, seen = out.getvalue(), iter([view(LENSES[0], 0, 0, 0), view(LENSES[0], 0, 0, .2), None])
    monkeypatch.setattr(module, "features", lambda *_: next(seen))
    agent.lens, agent.lens_locked, agent.body = LENSES[0], True, [None, None]

    async def look(jpeg, pose):
        agent._show(picture)
        sight, note = await agent._sight(jpeg, agent.shown, picture)
        agent._locate(sight, pose, note)
        return json.loads(json.dumps(agent.now()))["sight"]

    def see(*args):
        return asyncio.run(look(*args))
    first = see(b"1", (0, 0, 0))
    assert first["matches"] == 0 and "why" not in first
    second = see(b"2", (0, 0, 1.2))                      # the wheels slipped
    assert second["old"] == first["id"] and second["points"] and second["trusted"] and abs(second["off"][0] + 57) < 5
    assert (see(b"3", (0, 0, 0)))["why"] == "too little to see in this picture"
    for _ in range(6):
        agent._show(picture)
    assert agent.picture(first["id"]) and agent.picture(999) is None         # kept as long as it knows the place
    agent._new_place()
    assert agent.sight is None


def test_a_person_can_choose_the_rover(agent, monkeypatch):
    m, bat, sent, refuse = agent.mrr, {"battery": {"full": 2068}}, [], []

    async def call(event, payload, timeout=5):
        sent.append((event, payload))
        if refuse:
            raise RuntimeError(refuse[0])
        return {"success": True}

    async def emit(*_, **__):
        pass
    monkeypatch.setattr(m, "call", call)
    monkeypatch.setattr(m.sio, "emit", emit)

    def choose(rid):
        try:
            asyncio.run(agent.choose_rover(rid))
        except ValueError as e:
            return str(e)
    assert "Press Drive" in choose("WALL-E")
    monkeypatch.setattr(type(m), "connected", True)
    m.session = {"role": "user", "mode": "open", "socketId": "me", "assignment": {"roverId": "Splat"}, "roster": [
        {"id": "Cozmo"}, {"id": "Splat", **bat, "turn": {"queue": [{"socketId": "me", "name": "Scoop"}]}},
        {"id": "WALL-E", **bat, "turn": {"queue": [{"socketId": "x", "name": "caydu"}]}}, {"id": "Shut", **bat, "locked": True, "lockReason": "wheel off"},
        {"id": "Eve", **bat, "locked": True, "lockReason": "private", "private": {"enabled": True, "open": False, "safety": {"speedLimitEnabled": True, "speedLimitMaxWheelSpeed": 150}}}]}
    m.rover = "Splat"
    assert "not a Roomba" in choose("Cozmo") and "no such" in choose("Nope")
    assert choose("Splat") is None and not sent                 # it has that one
    assert choose("WALL-E") is None and sent == [("session:requestControl", {"roverId": "WALL-E"})]
    assert [r["people"] for r in agent.status()["rovers"]] == [[], [], ["caydu"], [], []]
    # The server has the last word on all of these: it knows who is an admin and who was given access.
    notes = {r["id"]: r["note"] for r in agent.rovers()}
    assert "wheel off" in notes["Shut"] and "private" in notes["Eve"] and not notes["WALL-E"]
    assert choose("Shut") is None and choose("Eve") is None and sent[-1][1] == {"roverId": "Eve"}
    m.session["canLeaveRover"] = False
    refuse.append("Dock and charge your current rover before switching.")
    assert "Dock and charge" in choose("WALL-E") and "docked and charging first" in agent.rovers()[2]["note"]
    m.session["canLeaveRover"] = True
    m.session["mode"], refuse[0] = "admin", "Admins only"
    assert "for admins only" in choose("WALL-E")
    m.session["serverMode"] = "restricted"
    assert "restricted mode" in choose("WALL-E") and "own identity key" in m.closed()
    m.session["role"], m.rover = "admin", "Eve"
    agent.store.save({"speed": 400})
    assert m.closed() == "" and agent._cruise() == 150


def test_a_large_message_does_not_break_the_connection(tmp_path):
    import socketio

    from slopdriver.mrr import MRR
    server = socketio.AsyncServer(async_mode="aiohttp", max_http_buffer_size=1 << 26)

    @server.event
    async def connect(sid, environ, auth):
        await server.emit("kinect:pointCloudFrame", ({}, bytes(5 << 20)), to=sid)

    @server.on("nickname:set")
    async def nickname(sid, data):
        return {"success": True, "nickname": data["nickname"]}

    async def go():
        app = web.Application()
        server.attach(app)
        async with TestServer(app) as s:
            store = Store(tmp_path / "x.sqlite")
            m = MRR({**store.settings, "mrr_url": str(s.make_url("/")).rstrip("/")}, store.identity, None, lambda *a, **k: None)
            await m.connect()
            await asyncio.sleep(.3)
            assert m.connected and (await m.rename("Scoop")) == "Scoop"
            await m.disconnect()
    asyncio.run(go())


def arrive(agent, monkeypatch, ends, ok):
    """Drive up to a person two metres ahead, and stop at x = ends."""
    async def move(d, m):
        agent.odo.x, m.ok = ends, ok
    monkeypatch.setattr(agent, "_move", move)
    monkeypatch.setattr(type(agent.lens), "floor_point", lambda *_: (0, 2.0))
    agent.mrr.frame = agent.view = picture()
    d = {"act": "approach", "to": brain.GOAL, "name": "person", "x": 500, "y": 700, "plan": "", "boxes": []}
    asyncio.run(agent._act(d, (0, 0, 0)))


def test_knows_that_it_got_there_when_it_can_no_longer_see_it(agent, monkeypatch):
    agent.new_mission("find the person and tell them a story")
    arrive(agent, monkeypatch, 1.7, False)               # it bumped into the chair of the person
    seen = {"doubt": "Only a monitor.", "goal_in_view": False, "things": []}
    text = agent._situation(agent.odo.pose, seen)
    assert "(person)" in text and "does not seem to be in the picture" not in text and "tell" in agent.actions()
    kinds = [s["properties"]["act"]["const"] for s in brain.schema(agent.actions(), False, there=bool(agent._there()))["anyOf"]]
    assert "done" in kinds and "tell" in kinds
    agent.odo.x = .5
    assert not agent._there() and "does not seem to be in the picture" in agent._situation(agent.odo.pose, seen)


def test_a_bump_far_from_the_goal_is_not_there(agent, monkeypatch):
    agent.new_mission("find the person")
    arrive(agent, monkeypatch, .8, False)
    assert agent.reached is None


def test_tells_in_pieces_and_only_then_is_done(agent, monkeypatch):
    agent.new_mission("find the person and tell them a story")
    arrive(agent, monkeypatch, 1.87, True)
    said = []

    async def say(text, aloud=False):
        said.append(text)

    async def quick(_):
        pass
    monkeypatch.setattr(agent.mrr, "say", say)
    answers(agent, monkeypatch, main_thing="person", is_goal=True, close=False, parts=[{"part": "tell the story", "deed": 0}])
    asyncio.run(agent._other({"act": "done", "plan": "", "see": ""}))
    assert "still to do: tell the story" in agent.history[-1]["result"] and agent._there()
    answers(agent, monkeypatch, parts=["I woke up.", "I hit a box.", "The end."])
    monkeypatch.setattr("slopdriver.agent.asyncio.sleep", quick)
    asyncio.run(agent._other({"act": "tell", "about": "my day", "plan": "", "see": ""}))
    assert said == ["I woke up.", "I hit a box.", "The end."] and agent.cfg["mission_goal"]
    answers(agent, monkeypatch, main_thing="person", is_goal=True, close=False, parts=[])
    asyncio.run(agent._other({"act": "done", "plan": "", "see": ""}))
    assert agent.cfg["mission_goal"] == ""


def test_another_server_is_another_building(agent):
    asyncio.run(agent.change_settings({"mrr_url": "https://one.example"}))
    agent.album.add(picture(), "the seal", "Oreo")
    agent.sights.append("seal")
    agent.purpose = {"goal": "find the seal", "since": 0}
    agent.store.put("purpose", json.dumps(agent.purpose))
    asyncio.run(agent.change_settings({"mrr_url": "https://two.example"}))
    assert not agent.album.count() and not agent.sights and agent.purpose is None and agent.mrr.identity == agent.store.identity
    assert agent.status()["tally"]["forward"] == 0
    asyncio.run(agent.change_settings({"mrr_url": "https://one.example"}))
    assert agent.album.count() == 1 and agent.purpose["goal"] == "find the seal"


def test_a_link_is_sent_as_not_to_be_spoken(agent, monkeypatch):
    sent = []

    async def call(event, payload, timeout=5):
        sent.append(payload)

    async def share(_):
        return "https://pictures.example/1.jpg"
    monkeypatch.setattr(agent.mrr, "call", call)
    monkeypatch.setattr(agent.mrr, "permitted", lambda: True)
    monkeypatch.setattr(agent, "_share", share)
    agent.store.save({"speak_aloud": True})
    agent.last_said = -99
    asyncio.run(agent._say("Look at this", True, 1))
    assert [(p["text"], p["tts"]["speak"]) for p in sent] == [("Look at this", True), ("https://pictures.example/1.jpg", False)]


def test_long_talks_need_a_reason(agent):
    assert "tell" not in did(agent)
    agent.store.save({"mission_goal": "cheer up the people"})
    assert "tell" in did(agent)
