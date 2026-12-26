import asyncio
import io
import json

import pytest
from PIL import Image

from slopdriver.agent import Agent, agree, contact_sheet, resize
from slopdriver.store import Store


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
    assert {"approach", "go", "turn_left", "turn_right", "back_up", "look_around"} <= set(did(agent))


def test_after_a_turn_it_drives_or_looks_around(agent):
    assert "turn_left" in did(agent, "turn_right 90", "go: floor")
    acts = did(agent, "turn_right 90")
    assert "turn_left" not in acts and "turn_right" not in acts and "look_around" in acts and "go" in acts


def test_never_asks_for_a_second_scan_right_after_one(agent):
    assert "look_around" not in did(agent, "look_around", "face view B")


def test_scan_comes_back_after_driving_on(agent):
    agent.looked.append((0, 0))
    assert "look_around" not in did(agent, "go: floor")
    assert "look_around" in did(agent, "turn_left 90", "turn_left 90")
    agent.odo.x = 1.5
    assert "look_around" in did(agent, "go: floor")


def test_bumped_rover_cannot_choose_forward(agent):
    agent.contacts.active = {"bumpLeft"}
    acts = did(agent, "go: floor")
    assert "go" not in acts and "approach" not in acts and "back_up" in acts


def test_there_is_always_a_way_to_move(agent):
    agent.contacts.active = {"bumpLeft"}
    for h in (["turn_left 90"] * 3, ["look_around", "face view A"], ["turn_left 9", "face view A"]):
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
    assert Image.open(io.BytesIO(contact_sheet({"A": (picture(), 0), "B": (picture(), 1)}))).size[0] == 800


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

    async def settle():
        pass
    monkeypatch.setattr(agent.llm, "see", see)
    monkeypatch.setattr(agent, "_settle", settle)
    agent.mrr.frame = picture()


def test_done_needs_a_second_look_to_agree(agent, monkeypatch):
    agent.new_mission("find the fish")
    d = {"act": "done", "plan": "", "see": ""}
    answers(agent, monkeypatch, main_thing="a toy truck", is_goal=False, close=True)
    asyncio.run(agent._other(d))
    assert agent.cfg["mission_goal"] and "toy truck" in agent.history[-1]["result"]
    assert "done" not in agent.actions()
    answers(agent, monkeypatch, main_thing="fish plushie", is_goal=True, close=True)
    asyncio.run(agent._other(d))
    assert agent.cfg["mission_goal"] == ""


def test_turns_away_after_backing_off_a_bump(agent):
    did(agent, "go: floor", "back_up 50 cm")
    agent.history[0]["result"] = "drove 0.1 m, then bumped into something on your front"
    acts = agent.actions()
    assert "go" not in acts and "approach" not in acts and "turn_left" in acts


def test_lens_settles_only_when_measurements_agree():
    f = "fisheye"
    assert agree([(143, f), (173, f), (146, f)]) is None
    assert agree([(143, f), (173, f), (146, f), (149, f), (60, "pinhole"), (146, f)]) == (146, f)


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
    asyncio.run(agent._say("Look, a fish https://made.up/x.jpg", True, picture()))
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
    asyncio.run(agent._say("Look, a fish", True, picture()))
    assert sent == ["Look, a fish"]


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
