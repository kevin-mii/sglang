#!/usr/bin/env python3
"""Per-arm means (cold/warm) of the key milestones, from logs/runs/<arm>_rN.<mode>.log."""
import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from parse_runs import parse  # noqa: E402

KEYS = ["cli_ready", "worker_up", "dit", "te", "load_end", "dit_first", "total"]
runs = collections.defaultdict(list)
fails = collections.Counter()
for p in sorted(glob.glob("/workspace/study/logs/runs/*_r[0-9].*.log")):
    m = re.match(r"(.+)_r\d\.(cold|warm)\.log", os.path.basename(p))
    arm, mode = m.groups()
    txt = open(p, errors="replace").read()
    if "exit=0" not in txt:
        fails[(arm, mode)] += 1
    runs[(arm, mode)].append(parse(p))

order = sys.argv[1:] or sorted({a for a, _ in runs})
print("| arm | mode | n | " + " | ".join(KEYS) + " | failed |")
print("|---|---|---|" + "---|" * len(KEYS) + "---|")
for arm in order:
    for mode in ("cold", "warm"):
        rs = runs.get((arm, mode))
        if not rs:
            continue
        cells = []
        for k in KEYS:
            v = [r[k] for r in rs if k in r]
            cells.append(f"{sum(v)/len(v):.1f}" if v else "-")
        print(f"| {arm} | {mode} | {len(rs)} | " + " | ".join(cells) + f" | {fails[(arm, mode)]} |")
