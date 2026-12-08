#!/usr/bin/env python3
"""Extract startup milestones from run_gen.sh logs into a table.

Milestones are wall seconds since launch (the [   t] prefix):
  cli_ready      'Starting server...' (CLI imports + arg parsing done)
  worker_up      first worker log line (worker spawn + imports)
  load_start     'Loading pipeline modules...'
  dit/te/ie/vae  per-component load seconds (from the 'Loading X' -> 'Loaded X' spans)
  load_end       'Pipeline instantiated'
  ready          'Scheduler loop started'
  te_run/ie_run/vae_enc  first-request stage seconds (JIT shows up here)
  dit_first      'DenoisingStage started' = time to first DiT forward
  step1          first denoise step done (tqdm 1/2), estimated as dit_first + step-1 time
  total          process wall time
usage: parse_runs.py LOG...
"""
import re
import sys

T = re.compile(r"^\[\s*([\d.]+)\]")


def parse(path):
    m = {}
    spans = {}
    for line in open(path, errors="replace", newline="\n"):
        t = T.match(line)
        if not t:
            if line.startswith("exit="):
                m["total"] = int(re.search(r"total=(\d+)", line).group(1)) / 1000
            continue
        ts = float(t.group(1))
        if "Starting server..." in line:
            m.setdefault("cli_ready", ts)
        elif "NUMA" in line or "GPU 0 worker bound" in line:
            m.setdefault("worker_up", ts)
        elif "Loading pipeline modules..." in line:
            m.setdefault("load_start", ts)
        elif "Pipeline instantiated" in line:
            m.setdefault("load_end", ts)
        elif "Scheduler loop started" in line:
            m.setdefault("ready", ts)
        elif "[DenoisingStage] started" in line:
            m.setdefault("dit_first", ts)
        for comp in ("transformer", "text_encoder", "image_encoder", "vae"):
            if re.search(rf"Loading {comp} from", line):
                spans[comp] = [ts, None]
            if re.search(rf"Loaded {comp}:", line) and comp in spans:
                spans[comp][1] = ts
        s = re.search(r"\[(TextEncodingStage|ImageEncodingStage|ImageVAEEncodingStage)\] finished in ([\d.]+)", line)
        if s:
            m[{"TextEncodingStage": "te_run", "ImageEncodingStage": "ie_run",
               "ImageVAEEncodingStage": "vae_enc"}[s.group(1)]] = float(s.group(2))
        s = re.search(r"1/2 \[[\d:]+<[\d:]+,\s+([\d.]+)s/it\]", line)
        if s and "dit_first" in m:
            m.setdefault("step1", m["dit_first"] + float(s.group(1)))
    for comp, key in (("transformer", "dit"), ("text_encoder", "te"),
                      ("image_encoder", "ie"), ("vae", "vae")):
        if comp in spans and spans[comp][1] is not None:
            m[key] = spans[comp][1] - spans[comp][0]
    return m


COLS = ["cli_ready", "worker_up", "load_start", "dit", "te", "ie", "vae", "load_end",
        "ready", "te_run", "ie_run", "vae_enc", "dit_first", "step1", "total"]


def main():
    print("| run | " + " | ".join(COLS) + " |")
    print("|---|" + "---|" * len(COLS))
    for p in sys.argv[1:]:
        m = parse(p)
        name = p.rsplit("/", 1)[-1].removesuffix(".log")
        print(f"| {name} | " + " | ".join(f"{m[c]:.1f}" if c in m else "-" for c in COLS) + " |")


if __name__ == "__main__":
    main()
