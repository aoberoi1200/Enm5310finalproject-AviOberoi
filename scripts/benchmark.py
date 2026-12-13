"""Measure training speed on this machine and estimate the sweep's duration.

Times a few training steps at several CPU thread counts. Small networks
like these often run fastest on few threads, and the default can be much
slower on a machine with many cores.

Usage:
    python scripts/benchmark.py
"""

import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.dataset import balanced_pool  # noqa: E402
from fdclosure.model import ClosureNet, collate, loss_fn  # noqa: E402
from fdclosure.train import take  # noqa: E402

ROUNDS, STEPS, BATCH = 5, 40, 64
# Rounds x steps over the default sweep: 8 mixed runs plus 8 shallow runs, 40 epochs each.
SWEEP_ROUND_STEPS = 564_000


def seconds_per_step(data, threads: int) -> float:
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = ClosureNet(rounds=ROUNDS)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    index = torch.arange(BATCH)
    for step in range(STEPS + 5):
        if step == 5:  # the first few steps are warm-up
            started = time.perf_counter()
        batch = take(data, index)
        loss = loss_fn(model(batch), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (time.perf_counter() - started) / STEPS


def main() -> None:
    pool, _ = balanced_pool(random.Random(0), per_depth=8, max_depth=7)
    data = collate(pool)
    cores = os.cpu_count() or 1
    default = torch.get_num_threads()
    candidates = sorted({t for t in (1, 2, 4, 8, default) if t <= max(cores, default)})

    print(f"This machine reports {cores} logical cores; PyTorch defaults to {default} threads.\n")
    print(f"{'threads':>8} {'ms per step':>12} {'est. full sweep':>16}")
    results = {}
    for threads in candidates:
        per_step = seconds_per_step(data, threads)
        results[threads] = per_step
        minutes = per_step / ROUNDS * SWEEP_ROUND_STEPS / 60
        mark = "  (default)" if threads == default else ""
        print(f"{threads:>8} {1000 * per_step:>12.1f} {minutes:>12.0f} min{mark}")

    best = min(results, key=results.get)
    print(f"\nFastest: {best} thread(s). Run the sweep with:  python scripts/sweep.py --threads {best}")
    print("The estimate covers training only and assumes one run at a time.")


if __name__ == "__main__":
    main()
