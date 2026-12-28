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


def test_every_server_has_its_own_memory(tmp_path):
    s = Store(tmp_path / "m.sqlite")
    s.save({"mrr_url": "https://one.example", "nickname": "Ada", "cookie_user_id": "cu_" + "a" * 32, "admin_token": "secret", "speed": 400})
    s.remember("The seal is next to the shark")
    s.put("lens:Oreo", "[1]")
    first = s.identity
    # The page sends every field along with the new address.
    s.save({"mrr_url": "https://two.example", "nickname": "Ada", "cookie_user_id": "cu_" + "a" * 32, "speed": 400})
    assert not s.facts() and not s.get("lens:Oreo") and s.identity != first
    assert s.settings["nickname"] == DEFAULTS["nickname"] and not s.settings["cookie_user_id"] and not s.settings["admin_token"]
    assert s.settings["speed"] == 400
    s.save({"mission_goal": "wave"})
    s.save({"mrr_url": "https://one.example"})
    assert s.facts() == ["The seal is next to the shark"] and s.identity == first and s.settings["admin_token"] == "secret" and not s.settings["mission_goal"]
    assert b"secret" not in (tmp_path / "m.sqlite").read_bytes()
    assert Store(tmp_path / "m.sqlite").settings == s.settings


def test_one_memory_for_all_goes_to_the_server_it_was_at(tmp_path):
    db = sqlite3.connect(tmp_path / "m.sqlite")
    db.executescript("""CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT); CREATE TABLE facts (id INTEGER PRIMARY KEY, text TEXT UNIQUE);
        CREATE TABLE log (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, body TEXT);
        INSERT INTO facts(text) VALUES ('The seal is here'); INSERT INTO config VALUES ('identity','abc');""")
    db.execute("INSERT INTO config VALUES ('settings',?)", (json.dumps({"mrr_url": "https://one.example:8443", "nickname": "Ada"}),))
    db.commit()
    db.close()
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "1.jpg").write_bytes(b"x")
    for _ in range(2):
        s = Store(tmp_path / "m.sqlite")
        assert s.facts() == ["The seal is here"] and s.identity == "abc" and s.settings["nickname"] == "Ada"
        assert (s.folder / "photos" / "1.jpg").exists()
