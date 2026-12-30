"""
Drive a Daytona GPU sandbox from this machine.

    export DAYTONA_API_KEY=...                  # never commit this
    python scripts/daytona.py create            # prints the new sandbox id
    python scripts/daytona.py run  <id> "nvidia-smi"
    python scripts/daytona.py bg   <id> "python -m hunch.train.train ..." train.log
    python scripts/daytona.py tail <id> train.log
    python scripts/daytona.py pull <id> runs/x/ckpt.pt checkpoints/ckpt.pt
    python scripts/daytona.py sync <id> runs/x checkpoints 60 2   # hourly copies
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
import urllib.parse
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


def pull(sid, remote, local):
    """Download one file from the box, streaming to disk; verify the size; replace atomically."""
    size = int(run(sid, f"stat -c %s {shlex.quote(remote)}")[1].strip())
    key = os.environ.get("DAYTONA_API_KEY") or sys.exit("set DAYTONA_API_KEY")
    url = f"{TOOLBOX}/{sid}/files/download?" + urllib.parse.urlencode({"path": remote})
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    tmp = local + ".part"
    got = 0
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(8 << 20):
            f.write(chunk)
            got += len(chunk)
    if got != size:
        os.remove(tmp)
        sys.exit(f"size mismatch for {remote}: got {got}, expected {size}")
    os.replace(tmp, local)
    print(f"pulled {remote} -> {local} ({size / 1e9:.2f} GB)")


def push(sid, local, remote):
    """Upload one file to the box (curl streams it), then verify the size on the box."""
    import subprocess
    key = os.environ.get("DAYTONA_API_KEY") or sys.exit("set DAYTONA_API_KEY")
    run(sid, f"mkdir -p {shlex.quote(os.path.dirname(remote))}")
    url = f"{TOOLBOX}/{sid}/files/upload?" + urllib.parse.urlencode({"path": remote})
    subprocess.run(["curl", "-sS", "--fail", "-X", "POST", "-H", f"Authorization: Bearer {key}",
                    "-F", f"file=@{local}", url], check=True)
    size = int(run(sid, f"stat -c %s {shlex.quote(remote)}")[1].strip())
    if size != os.path.getsize(local):
        sys.exit(f"size mismatch for {remote}: box has {size}, expected {os.path.getsize(local)}")
    print(f"pushed {local} -> {remote} ({size / 1e9:.2f} GB)")


def sync(sid, rdir, ldir, every_min, keep):
    """Every `every_min` minutes, copy the newest checkpoint and the log to `ldir`.
    Stops after copying the final checkpoint (when the training process has exited)."""
    import glob
    import time
    rdir = rdir if rdir.startswith("/") else f"{WORKDIR}/{rdir}"
    os.makedirs(ldir, exist_ok=True)
    while True:
        try:
            _, out = run(sid, f"ls {rdir}/ckpt_*.pt 2>/dev/null | tail -1; "
                              f"pgrep -f "[h]unch.train.train" >/dev/null && echo RUNNING || echo DONE")
            lines = out.split()
            newest, running = (lines[0] if len(lines) > 1 else None), lines[-1] == "RUNNING"
            if newest:                              # checkpoint first: it matters most
                local = os.path.join(ldir, os.path.basename(newest))
                if not os.path.exists(local):
                    pull(sid, newest, local)        # written atomically, so it is stable
                    for old in sorted(glob.glob(os.path.join(ldir, "ckpt_*.pt")))[:-keep]:
                        os.remove(old)
            # the log grows while we read it: snapshot it on the box first
            run(sid, f"cp {rdir}/log.jsonl /tmp/hunch_log_snapshot.jsonl")
            pull(sid, "/tmp/hunch_log_snapshot.jsonl", os.path.join(ldir, "log.jsonl"))
            print(time.strftime("%H:%M"), "training", "running" if running else "finished",
                  "| newest", os.path.basename(newest or "-"), flush=True)
            if not running:
                return
        except (SystemExit, Exception) as e:          # a network blip must not end the sync
            print(time.strftime("%H:%M"), "sync error, will retry:", e, flush=True)
        time.sleep(every_min * 60)


def main():
    op, *args = sys.argv[1:] or ["help"]
    if op == "create":
        r = call("POST", f"{API}/sandbox", {
            "gpu": 1, "cpu": 16, "memory": 64, "disk": 100,
            "autoStopInterval": 0, "autoDeleteInterval": 0,   # GPU boxes must be ephemeral
            "labels": {"purpose": "test"},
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
        # setsid + no stdin: fully detached, so the toolbox's 600 s command timeout
        # (which kills the launching shell) cannot take the job down with it
        try:
            run(sid, f"cd {WORKDIR} && setsid nohup bash -c {shlex.quote(cmd)} "
                     f"> {log} 2>&1 < /dev/null & disown; echo started", timeout=15)
        except SystemExit:
            pass        # the toolbox waits on the detached job and times out; that's fine
        print(f"launched; check with: tail {sid} {log}")
    elif op == "tail":
        n = args[2] if len(args) > 2 else "30"
        print(run(args[0], f"tail -n {n} {WORKDIR}/{args[1]}")[1], end="")
    elif op == "pull":                      # pull <id> <remote path> <local path>
        sid, remote, local = args
        remote = remote if remote.startswith("/") else f"{WORKDIR}/{remote}"
        pull(sid, remote, local)
    elif op == "push":                      # push <id> <local path> <remote path>
        sid, local, remote = args
        remote = remote if remote.startswith("/") else f"{WORKDIR}/{remote}"
        push(sid, local, remote)
    elif op == "sync":                      # sync <id> <remote run dir> <local dir> [minutes] [keep]
        sid, rdir, ldir = args[:3]
        every = float(args[3]) if len(args) > 3 else 60
        keep = int(args[4]) if len(args) > 4 else 2
        sync(sid, rdir, ldir, every, keep)
    elif op == "stop":
        print(call("POST", f"{API}/sandbox/{args[0]}/stop").get("state", "stop requested"))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
