import json

import pytest

from slopdriver import brain
from slopdriver.grammar import to_grammar

ALL = ["approach", "go", "turn_left", "turn_right", "back_up", "wait", "done"]


def names(options):
    return [o["properties"]["act"]["const"] for o in options]


def test_only_offered_actions_can_be_written():
    s = brain.schema(["turn_left", "back_up"])
    assert names(s["anyOf"]) == ["turn_left", "back_up"]
    assert "goal_in_view" not in s["anyOf"][0]["properties"]


def test_what_it_saw_limits_what_it_can_choose():
    seen = names(brain.schema(ALL, goal_seen=True)["anyOf"])
    unseen = names(brain.schema(ALL, goal_seen=False)["anyOf"])
    assert "approach" in seen and "done" in seen and "turn_left" not in seen
    assert "turn_left" in unseen and "done" not in unseen and "approach" not in unseen


def test_looking_is_asked_without_history():
    assert "What you did" not in brain.eyes("Find the ball") and "Find the ball" in brain.eyes("Find the ball")


def test_approach_uses_the_box_from_the_look():
    seen = {"doubt": "a ball", "goal_in_view": True, "bbox_2d": [0, 0, 100, 600], "things": [{"label": "ball", "bbox_2d": [0, 0, 99, 600]}]}
    d = brain.parse('{"plan": "p", "act": "approach"}', ["approach"], seen=seen)
    assert (d["x"], d["y"], d["see"]) == (50, 600, "ball")


def test_goal_in_view_can_still_turn_away_from_a_bump():
    opts = brain.schema(["turn_left", "back_up"], goal_seen=True)["anyOf"]
    assert "turn_left" in names(opts)


def test_parse_checks_and_clamps():
    d = brain.parse(json.dumps({"things": [{"label": "box", "bbox_2d": [1, 2, 3, 4]}, {"label": "purple rug", "bbox_2d": [0, 0, 9, 9]}], "plan": "b", "act": "go", "to": "door", "x": 5000, "y": 600}), ["go"])
    assert d["x"] == 1000 and d["say"] == "" and d["see"] == "box, purple rug" and d["boxes"] == [("box", [1, 2, 3, 4])] and brain.describe_action(d) == "go: door"
    for bad in ({"act": "go", "x": 1}, {"act": "fly"}, {"act": "turn_left", "degrees": None}):
        with pytest.raises(ValueError):
            brain.parse(json.dumps(bad), ["go", "turn_left"])


def test_box_becomes_the_floor_contact_point():
    answer = {"see": "", "goal_in_view": True, "plan": "", "act": "approach", "to": "ball", "bbox_2d": [100, 400, 201, 560]}
    d = brain.parse(json.dumps(answer), ["approach"])
    assert (d["x"], d["y"], d["to"]) == (150, 560, "ball")
    with pytest.raises(ValueError):
        brain.parse(json.dumps({**answer, "bbox_2d": [1, 2]}), ["approach"])


def test_coordinates_are_not_a_name():
    answer = {"plan": "", "act": "go", "to": "[600, 500, 910, 750]", "x": 500, "y": 600}
    assert brain.parse(json.dumps(answer), ["go"])["to"] == ""
    assert brain.parse(json.dumps({**answer, "to": "TV"}), ["go"])["to"] == "TV"


def test_grammar_allows_no_wasted_space():
    g = to_grammar(brain.schema(["go", "back_up"], talk=False))
    assert '"\\"act\\": " "\\"go\\""' in g and "\\n" not in g.split("char ::=")[0]
    assert g.startswith("root ::= ") and '({"' not in g


def test_tool_answers():
    s = brain.schema(["return_to", "tune"], places=["workbench"])
    assert "workbench" in to_grammar(s)
    d = brain.parse('{"plan": "", "act": "tune", "notes": [60, 200, 64, 67], "beat": 16}', ["tune"])
    assert d["notes"] == [60, 84, 64, 67] and d["beat"] == 16


def test_lists_of_texts_keep_their_space():
    assert '", " (' in to_grammar(brain.NAMING_SCHEMA) and '"," (int)' in to_grammar(brain.THINGS)


def test_past_sights_and_notes_stay_out_of_the_driving_prompt():
    text = brain.situation(mission="", name="Logan", history=[{"did": "go: couch", "result": "drove 1 m", "saw": "stuffed fish"}],
                           chat=[], sensors=[], place=[], battery="")
    assert "drove 1 m" in text and "stuffed fish" not in text


def test_headlight_only_offers_a_change():
    on = lambda lit: brain.schema(["headlight"], lit=lit)["anyOf"][0]["properties"]["on"]
    assert on(True) == {"const": False} and on(False) == {"const": True} and on(None) == {"type": "boolean"}


def test_told_when_the_goal_is_as_near_as_it_gets():
    text = brain.situation(mission="find the sign", name="Logan", history=[], chat=[], sensors=[], place=[], battery="",
                           seen={"goal_in_view": True, "doubt": "", "bbox_2d": [400, 100, 600, 200]})
    assert "can get no closer, the mission is finished: done" in text


def test_looking_knows_nothing_of_the_past_and_deciding_lists_nothing():
    assert "Mission" not in brain.eyes("") and set(brain.eyes_schema("")["properties"]) == {"things", "open_floor"}
    assert all("things" in o["properties"] for o in brain.eyes_schema("find it")["anyOf"])
    assert all("things" not in o["properties"] for o in brain.schema(["go", "turn_left"])["anyOf"])


def test_turn_to_offers_only_what_it_remembers():
    around = [(90.0, 1.5, "metal stairs"), (-140.0, 3, "a couch")]
    o = brain.schema(["turn_to"], around=around)["anyOf"][0]["properties"]
    assert o["what"]["enum"] == ["metal stairs", "a couch"]
    text = brain.situation(mission="", name="L", history=[], chat=[], sensors=[], place=[], battery="", around=around)
    assert "90 degrees left: metal stairs (1.5 m)" in text and "140 degrees right: a couch (3.0 m)" in text
    assert brain.parse('{"plan": "p", "act": "turn_to", "what": "a couch"}', ["turn_to"])["what"] == "a couch"


def test_open_floor_says_which_way_leads_there():
    def text(*can):
        return brain.situation(mission="", name="L", history=[], chat=[], sensors=[], place=[], battery="", can=can,
                               seen={"things": [], "open_floor": {"left": True, "middle": True, "right": False}})
    assert "on the left (to your left: go there), in the middle." in text("go", "turn_left", "turn_right")
    assert "on the left (to your left: turn_left), in" in text("turn_left", "turn_right", "back_up")
    assert "on the left (to your left: go there), in" in text("go")
    assert "on the left, in the middle." in text("back_up")
