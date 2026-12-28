#!/usr/bin/env python3
"""Record what each Modal run cost and stop the work when the cap is reached.

    spend.py add --spike newton19 --gpu T4 --seconds 140 --cores 2 --mem-gib 4 --note "20 boxes, 2 solvers"
    spend.py check --spike newton19 --usd 0.2   # exit 3 when a run that may cost 0.2 USD would pass a cap
    spend.py total
    spend.py billed                        # what Modal itself has billed, per app

`add` computes the figure from wall time and the per-second rates of https://modal.com/pricing (read 2026-12-27).
It misses image builds and runs still going, so the total cap is held against Modal's own billing report for our
apps (names starting with `r2s-`), read again every ten minutes. `add` and `check` exit with status 3 and print STOP once a cap is reached; a caller that
sees that stops launching runs and reports.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "docs" / "spend.jsonl"
CAP_USD = 8.0
PER_SPIKE_USD = 0.60
GPU_PER_SECOND = {
    "none": 0.0,
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}
CPU_PER_CORE_SECOND = 0.0000131
MEMORY_PER_GIB_SECOND = 0.00000222


def per_second(gpu: str, cores: float, mem_gib: float) -> float:
    """USD for a container of this size."""
    return GPU_PER_SECOND[gpu] + cores * CPU_PER_CORE_SECOND + mem_gib * MEMORY_PER_GIB_SECOND


def _caps(item: str) -> tuple[float, float]:
    """(total cap, cap for this item) — from docs/spend-caps.json when it exists. `$R2S_SPEND_AT_MOST` is what somebody has allowed for this
    very item, see core/remote.py."""
    path = LOG.with_name("spend-caps.json")
    caps = json.loads(path.read_text()) if path.exists() else {}
    per_item = caps.get("items", {}).get(item, caps.get("per_item_usd", PER_SPIKE_USD))
    return caps.get("total_usd", CAP_USD), float(os.environ.get("R2S_SPEND_AT_MOST", per_item))


def _billed(max_age_s: float = 600) -> dict[str, float]:
    """USD per app of ours since the project began, from Modal's billing report. Empty when it cannot be read."""
    kept = LOG.resolve().with_name("spend-billed.json")
    if kept.exists() and time.time() - kept.stat().st_mtime < max_age_s:
        return json.loads(kept.read_text())
    # Without an explicit end the running hour is left out.
    end = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)).date().isoformat()
    command = ["modal", "billing", "report", "--start", "2026-12-27", "--end", end, "--resolution", "h", "--json"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
        apps: dict[str, float] = {}
        for row in json.loads(done.stdout):
            if row["description"].startswith("r2s-"):
                apps[row["description"]] = apps.get(row["description"], 0.0) + float(row["cost"])
    except (OSError, subprocess.SubprocessError, ValueError):
        return json.loads(kept.read_text()) if kept.exists() else {}
    part = kept.with_name(f".{kept.name}.{os.getpid()}")  # another check may be reading the old one
    part.write_text(json.dumps(apps, indent=1, sort_keys=True) + "\n")
    part.replace(kept)
    return apps


def _rows() -> list[dict]:
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("--spike", required=True)
    add.add_argument("--gpu", required=True, choices=sorted(GPU_PER_SECOND))
    add.add_argument("--seconds", required=True, type=float, help="wall seconds the remote function ran")
    add.add_argument("--cores", type=float, default=1.0)
    add.add_argument("--mem-gib", type=float, default=2.0)
    add.add_argument("--note", default="")
    check = commands.add_parser("check", help="exit 3 when the cap for this item or the total is reached")
    check.add_argument("--spike", required=True)
    check.add_argument("--usd", type=float, default=0.0, help="worst-case cost of what is about to start")
    commands.add_parser("total")
    commands.add_parser("billed")
    args = parser.parse_args()

    if args.command == "billed":
        apps = _billed(max_age_s=0)
        for name, usd in sorted(apps.items(), key=lambda item: -item[1]):
            print(f"{usd:8.3f}  {name}")
        print(f"{sum(apps.values()):8.3f}  BILLED (cap {_caps('')[0]:.2f})")
        return

    if args.command == "add":
        rate = per_second(args.gpu, args.cores, args.mem_gib)
        row = {
            "at": datetime.datetime.now().isoformat(timespec="seconds"),
            "spike": args.spike,
            "gpu": args.gpu,
            "seconds": round(args.seconds, 1),
            "cores": args.cores,
            "mem_gib": args.mem_gib,
            "usd": round(args.seconds * rate, 4),
            "note": args.note,
        }
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows = _rows()
    total = max(sum(row["usd"] for row in rows), sum(_billed().values()))
    by_spike: dict[str, float] = {}
    for row in rows:
        by_spike[row["spike"]] = by_spike.get(row["spike"], 0.0) + row["usd"]

    if args.command == "check":
        total_cap, item_cap = _caps(args.spike)
        billed = _billed()
        # `r2s-render` is what whole pipeline runs use of the area render: they are booked on `pipeline-run`
        apps = (f"r2s-{args.spike}-dev", f"r2s-spike-{args.spike}")
        mine = max(by_spike.get(args.spike, 0.0), *(billed.get(app, 0.0) for app in apps))
        if total + args.usd >= total_cap or mine + args.usd >= item_cap:
            print(
                f"STOP: {args.spike} has used {mine:.3f} of {item_cap:.2f} USD, everything {total:.3f} of {total_cap:.2f}; "
                f"this may cost {args.usd:.3f}. Shorten --timeout, use fewer containers, or raise the cap in docs/spend-caps.json."
            )
            sys.exit(3)
        return

    if args.command == "add":
        mine = by_spike[args.spike]
        total_cap, item_cap = _caps(args.spike)
        print(
            f"recorded {row['usd']:.4f} USD; {args.spike} so far {mine:.3f} / {item_cap:.2f}; everything {total:.3f} / {total_cap:.2f}"
        )
        if total > total_cap or mine > item_cap:
            print("STOP: spending cap reached, start no more Modal runs.")
            sys.exit(3)
        return

    for name, usd in sorted(by_spike.items(), key=lambda item: -item[1]):
        print(f"{usd:8.3f}  {name}")
    print(f"{total:8.3f}  TOTAL (cap {_caps('')[0]:.2f}, {len(rows)} runs)")


if __name__ == "__main__":
    main()
