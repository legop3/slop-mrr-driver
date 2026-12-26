"""Prints a recording as a readable story.

python -m slopdriver.story                    the hours there are
python -m slopdriver.story 20261226-15        what happened in that hour
python -m slopdriver.story 20261226-15 --from 15:20:00 --to 15:21:30 --full     with prompts, sensors and wheels
"""
import argparse
import json
import os
import pathlib
import time

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("hour", nargs="?")
p.add_argument("--from", dest="start", default="00:00:00")
p.add_argument("--to", dest="end", default="24:00:00")
p.add_argument("--full", action="store_true")
a = p.parse_args()
root = pathlib.Path(os.getenv("DATA_DIR", "data")) / "recordings"
if not a.hour:
    for d in sorted(root.glob("*/log.jsonl")):
        size = sum(f.stat().st_size for f in d.parent.iterdir())
        print(d.parent.name, f"{size / 1e6:.0f} MB")
    raise SystemExit
QUIET = {"instructions", "sensors", "state", "rover state", "wheels", "camera"}
for line in open(root / a.hour / "log.jsonl", encoding="utf-8"):
    try:
        d = json.loads(line)
    except ValueError:
        continue                    # cut off by a crash
    at, kind = time.strftime("%H:%M:%S", time.localtime(d.pop("t"))), d.pop("kind")
    if not a.start <= at <= a.end or kind in QUIET and not a.full:
        continue
    if kind == "model":
        print(at, "MODEL", f"{d['seconds']} s", " ".join(str(name) for _, name in d["pictures"]))
        if a.full:
            print("    " + d["prompt"].replace("\n", "\n    "))
        print("    =>", d["answer"] or "ERROR " + str(d["error"]))
    else:
        print(at, kind.upper(), json.dumps(d, ensure_ascii=False))
