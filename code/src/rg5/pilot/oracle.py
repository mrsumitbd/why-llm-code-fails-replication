"""Oracle check: splice each target's ground truth back and run its covering tests.

Targets that fail here (flaky or order-dependent tests, unparsable originals) are
excluded from the pilot analysis and listed in pilot/oracle_excluded.csv.

    python -m rg5.pilot.oracle --pilot data/pilot
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rg5.evaluate import evaluate_one


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.pilot.oracle")
    p.add_argument("--pilot", type=Path, default=Path("data/pilot"))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args(argv)
    with (args.pilot / "targets.jsonl").open() as f:
        targets = [json.loads(line) for line in f]
    by_repo = defaultdict(list)
    for t in targets:
        by_repo[t["repo"]].append(t)
    lock = threading.Lock()
    with (args.pilot / "oracle.jsonl").open("w") as out:

        def work(items):
            for t in items:
                gen = {
                    "gen_key": t["target_id"],
                    "model": "oracle",
                    "completion": "```python\n" + t["ground_truth"] + "```",
                }
                r = evaluate_one(t, gen, args.pilot, True, 300)
                r.pop("generated", None)
                with lock:
                    out.write(json.dumps(r) + "\n")

        with ThreadPoolExecutor(args.jobs) as ex:
            list(ex.map(work, by_repo.values()))


if __name__ == "__main__":
    main()
