"""
Drive a Daytona GPU sandbox from this machine.

    export DAYTONA_API_KEY=...                  # never commit this
    python scripts/daytona.py create            # prints the new sandbox id
    python scripts/daytona.py run  <id> "nvidia-smi"
    python scripts/daytona.py bg   <id> "python -m hunch.train.train ..." train.log
    python scripts/daytona.py tail <id> train.log
    python scripts/daytona.py status <id>
    python scripts/daytona.py stop <id>

Long jobs run with nohup inside the box, so they survive this script exiting.
Auto-stop is disabled at creation (a training run looks "idle" to Daytona).

Daytona requires GPU boxes to be EPHEMERAL: stopping one destroys it and its disk.
Copy checkpoints off the box before stopping it.
"""

import json
import os
import shlex
import sys
import urllib.error
import urllib.request

API = "https://app.daytona.io/api"
TOOLBOX = "https://proxy.app.daytona.io/toolbox"
WORKDIR = "/root/hunchGPT"

DOCKERFILE = """\
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git curl procps gcc g++ libc6-dev \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "torch>=2.14" numpy "datasets>=3.0" regex tqdm tiktoken pytest
"""


def call(method, url, body=None, timeout=120):
    key = os.environ.get("DAYTONA_API_KEY") or sys.exit("set DAYTONA_API_KEY")
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        print(f"HTTP {e.code}: {raw[:500]}", file=sys.stderr)
        if method != "DELETE":
            sys.exit(1)
    return json.loads(raw, strict=False) if raw.strip() else {}


def run(sid, cmd, timeout=600):
    r = call("POST", f"{TOOLBOX}/{sid}/process/execute",
             {"command": f"bash -lc {shlex.quote(cmd)}", "timeout": timeout}, timeout=timeout + 30)
    return r.get("exitCode"), r.get("result", "")


def main():
    op, *args = sys.argv[1:] or ["help"]
    if op == "create":
        r = call("POST", f"{API}/sandbox", {
            "gpu": 1, "cpu": 16, "memory": 64, "disk": 100,
            "autoStopInterval": 0, "autoDeleteInterval": 0,   # GPU boxes must be ephemeral
            "labels": {"purpose": "hunchgpt"},
            "buildInfo": {"dockerfileContent": DOCKERFILE},
        })
        print(r["id"], r.get("state"))
    elif op == "status":
        r = call("GET", f"{API}/sandbox/{args[0]}")
        print({k: r.get(k) for k in ("state", "errorReason", "gpu", "cpu", "memory", "disk",
                                     "autoStopInterval")})
    elif op == "run":
        code, out = run(args[0], args[1], int(args[2]) if len(args) > 2 else 600)
        print(out, end="")
        sys.exit(code or 0)
    elif op == "bg":
        sid, cmd, log = args
        code, out = run(sid, f"cd {WORKDIR} && nohup bash -c {shlex.quote(cmd)} > {log} 2>&1 & echo started $!")
        print(out, end="")
    elif op == "tail":
        n = args[2] if len(args) > 2 else "30"
        print(run(args[0], f"tail -n {n} {WORKDIR}/{args[1]}")[1], end="")
    elif op == "stop":
        print(call("POST", f"{API}/sandbox/{args[0]}/stop").get("state", "stop requested"))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
