import json
import sqlite3

import pytest

from slopdriver.store import DEFAULTS, Store, validate


def test_old_database_keeps_identity_and_server_but_drops_old_baggage(tmp_path):
    p = tmp_path / "m.sqlite"
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("INSERT INTO config VALUES ('identity','abc')")
    db.execute("INSERT INTO config VALUES ('settings',?)", (json.dumps({
        "mrr_url": "https://rover.example", "model": "qwen3-vl:4b-instruct", "num_ctx": 4096, "require_cliff": False,
        "nickname": "Bot", "mission_goal": "Be an independent MRR player. Choose your own activities."}),))
    db.commit()
    db.close()
    s = Store(p)
    assert s.identity == "abc" and s.settings["mrr_url"] == "https://rover.example" and s.settings["nickname"] == "Bot"
    assert s.settings["model"] == DEFAULTS["model"] and s.settings["mission_goal"] == ""


def test_validation_and_secrets(tmp_path):
    for bad in ({"mrr_url": "ftp://x"}, {"mrr_url": "http://a/path"}, {"speed": 900}, {"nope": 1}, {"speak_aloud": 1}):
        with pytest.raises(ValueError):
            validate(bad, DEFAULTS)
    s = Store(tmp_path / "m.sqlite")
    s.save({"ui_password": "hunter2"})
    assert "hunter2" not in json.dumps(s.public()) and s.public()["has_ui_password"]


def test_facts_do_not_repeat(tmp_path):
    s = Store(tmp_path / "m.sqlite")
    assert s.remember("Carpet likes the green rover best")
    assert not s.remember("Carpet likes the green rover the best")
    assert s.remember("The workshop door is usually closed")
    assert len(s.facts()) == 2
