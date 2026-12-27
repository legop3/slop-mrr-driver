import asyncio
import json
import subprocess
import sys

from slopdriver.llm import LLM
from slopdriver.recorder import Recorder


def lines(folder):
    return [json.loads(x) for f in sorted(folder.glob("*/log.jsonl")) for x in f.read_text().splitlines()]


def test_records_calls_once_per_picture_and_instruction(tmp_path):
    r = Recorder(tmp_path)
    for answer in ("one", "two"):
        r.call("be good", "what now", [("", b"jpeg")], answer, None, seconds=1)
    rows = lines(tmp_path)
    assert [x["kind"] for x in rows] == ["instructions", "model", "model"] and rows[2]["answer"] == "two"
    assert len(list(tmp_path.glob("*/*.jpg"))) == 1 and rows[1]["pictures"][0][1] == rows[2]["pictures"][0][1]


def test_only_changes_are_written(tmp_path):
    r = Recorder(tmp_path)
    for s in ({"a": 1, "b": 2}, {"a": 1, "b": 2}, {"a": 1, "b": 3}):
        r.changes("sensors", s)
    assert [x["changed"] for x in lines(tmp_path)] == [{"a": 1, "b": 2}, {"b": 3}]


def test_oldest_hours_go_first_and_other_files_stay(tmp_path):
    for name in ("20200101-01", "20200101-02"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.jsonl").write_bytes(b"x" * 600)
    (tmp_path / "mine").mkdir()
    Recorder(tmp_path, limit_gb=1e-6).write("x")
    left = {p.name for p in tmp_path.iterdir()}
    assert "20200101-01" not in left and {"20200101-02", "mine"} <= left


def test_trouble_with_the_disk_does_not_stop_driving(tmp_path):
    (tmp_path / "file").write_text("")
    r = Recorder(tmp_path / "file")
    r.write("x")
    assert r.picture(b"j") is None
    Recorder(tmp_path / "off", limit_gb=0).write("x")
    assert not (tmp_path / "off").exists()


def test_failed_calls_are_recorded_too(tmp_path, monkeypatch):
    llm = LLM(tmp_path, "qwen3.5-4b")
    llm.rec = Recorder(tmp_path / "recordings")

    async def ask(*_, **__):
        raise ValueError("Answer was cut off")
    monkeypatch.setattr(llm, "ask", ask)
    try:
        asyncio.run(llm.see("s", "t", [], None))
    except ValueError:
        pass
    assert "cut off" in lines(tmp_path / "recordings")[-1]["error"]
    hour = next((tmp_path / "recordings").iterdir()).name
    out = subprocess.run([sys.executable, "-m", "slopdriver.story", hour], env={"DATA_DIR": str(tmp_path), "PATH": ""}, capture_output=True, text=True)
    assert "MODEL" in out.stdout and "cut off" in out.stdout, out.stderr
