"""
Render runs/suite/*.json (from hunch.eval.suite) as a benchmark table image.

    python scripts/benchmark_table.py            # writes runs/suite/benchmark_table.{html,png} and assets/benchmarks.png
"""

import json
import shutil
import subprocess
from pathlib import Path

SUITE = Path("runs/suite")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# file, column title, subtitle, training tokens (as published; GPT-2's were never disclosed)
MODELS = [
    ("hunch", "hunch", "218M · 2026", "4.36B"),
    ("gpt2", "GPT-2", "124M · 2019", "undisclosed"),
    ("gpt2-medium", "GPT-2 Medium", "355M · 2019", "undisclosed"),
    ("opt-125m", "OPT", "125M · 2022", "180B"),
    ("pythia-160m", "Pythia", "160M · 2023", "300B"),
]
GROUPS = [
    ("Common sense", [("hellaswag", "HellaSwag"), ("winogrande", "Winogrande")]),
    ("Knowledge", [("arc_easy", "ARC-Easy")]),
    ("Language modelling", [("lambada", "LAMBADA")]),
]


def main():
    res = {f: json.loads((SUITE / f"{f}.json").read_text()) for f, *_ in MODELS}
    score = lambda f, t: 100 * res[f]["tasks"][t]["score"]      # noqa: E731
    tasks = [t for _, g in GROUPS for t, _ in g]

    head = "".join(f'<th class="{"us" if i == 0 else ""}">{t}<span>{s}</span></th>'
                   for i, (_, t, s, _) in enumerate(MODELS))
    body = ""

    def row(label, values, best=None, fmt=lambda v: f"{v:.1f}%"):
        cells = ""
        for i, v in enumerate(values):
            cls = ("us " if i == 0 else "") + ("best" if best is not None and v == best else "")
            cells += f'<td class="{cls}">{fmt(v) if isinstance(v, float) else v}</td>'
        return f"<tr><td class='name'>{label}</td>{cells}</tr>"

    for group, items in GROUPS:
        body += f"<tr class='group'><td colspan='{len(MODELS) + 1}'>{group}</td></tr>"
        for t, label in items:
            vals = [score(f, t) for f, *_ in MODELS]
            body += row(label, vals, max(vals))
    avg = [sum(score(f, t) for t in tasks) / len(tasks) for f, *_ in MODELS]
    body += f"<tr class='group'><td colspan='{len(MODELS) + 1}'>Overall</td></tr>"
    body += row("Average of 4", avg, max(avg))
    body += f"<tr class='group'><td colspan='{len(MODELS) + 1}'>Training</td></tr>"
    body += row("Training tokens", [m[3] for m in MODELS])

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#0b0b0c; font-family:-apple-system,'Helvetica Neue',Arial,sans-serif; color:#e8e8ea; }}
    .card {{ width:1160px; padding:48px 52px 36px; box-sizing:border-box; }}
    .top {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:34px; }}
    h1 {{ font-size:50px; font-weight:500; margin:0; letter-spacing:-0.5px; }}
    .brand {{ font-size:30px; font-weight:800; letter-spacing:1px; }}
    .brand b {{ background:#1d4ed8; color:#fff; padding:0 8px; margin-left:8px; font-size:22px; vertical-align:3px; }}
    table {{ width:100%; border-collapse:collapse; font-size:22px; }}
    th {{ font-weight:400; color:#e8e8ea; padding:16px 8px 14px; text-align:center; width:15%; line-height:1.25; }}
    th span {{ display:block; color:#8b8b90; font-size:19px; }}
    th.us {{ background:#0f2257; }}
    td {{ padding:11px 8px; text-align:center; border-top:1px solid #222226; font-variant-numeric:tabular-nums; }}
    td.name {{ text-align:left; color:#a6a6ab; width:25%; }}
    td.us {{ background:#0f2257; }}
    td.best {{ font-weight:700; color:#fff; background:#2a2a2e; }}
    td.us.best {{ background:#1d3fa8; }}
    tr.group td {{ color:#f4f4f5; font-size:22px; padding-top:20px; text-align:left; border-top:1px solid #2c2c30; }}
    .foot {{ color:#77777c; font-size:15px; margin-top:22px; line-height:1.5; }}
    </style></head><body><div class="card">
    <div class="top"><h1>Benchmark scores</h1><div class="brand">hunch<b>218M</b></div></div>
    <table><tr><th></th>{head}</tr>{body}</table>
    <div class="foot">Every score measured by the same harness on one MacBook: zero-shot, fp32, base models (no chat tuning).
    HellaSwag (10,042) and ARC-Easy (2,376): lowest loss per token. Winogrande (1,267): lowest loss after the blank.
    LAMBADA (5,153): last word predicted exactly. hunch: built and trained from scratch on FineWeb-Edu.</div>
    </div></body></html>"""
    (SUITE / "benchmark_table.html").write_text(html)
    png = SUITE / "benchmark_table.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=2", "--window-size=1160,960",
                    f"--screenshot={png.resolve()}", (SUITE / "benchmark_table.html").resolve().as_uri()],
                   check=True, capture_output=True)
    Path("assets").mkdir(exist_ok=True)
    shutil.copy(png, "assets/benchmarks.png")
    print("wrote", png, "and assets/benchmarks.png")


if __name__ == "__main__":
    main()
