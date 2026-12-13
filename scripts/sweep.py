"""Train one network for each number of rounds, for one or both designs.

Usage:
    python scripts/sweep.py                         # both designs, rounds 1-8
    python scripts/sweep.py --designs mixed
    python scripts/sweep.py --rounds 1 2 3 4 --seeds 1
    python scripts/sweep.py --seeds 1 2 3 4          # four more copies of every network
    python scripts/sweep.py --looped --rounds 3      # looped networks
    python scripts/sweep.py --threads 2 --jobs 3     # 3 runs at once, 2 threads each

Run scripts/benchmark.py first to find the fastest --threads for this machine.

Runs that already exist under runs/ are skipped, so the sweep can be stopped
and restarted. Use --redo to train them again.
"""

import argparse
import multiprocessing
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.train import TrainConfig, save_run, train  # noqa: E402


def run_one(job):
    """Train and save one run. Runs in a worker process when --jobs > 1."""
    config, out, threads = job
    import torch

    if threads:
        torch.set_num_threads(threads)
    started = time.time()
    model, record = train(config, log=lambda _: None)
    save_run(model, record, out)
    return config.name, record["val_accuracy_within_reach"], record["best_epoch"], time.time() - started


BAR = 0.98  # a network can reach 100% within its rounds; below this it is undertrained


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", nargs="+", choices=["mixed", "shallow"], default=["mixed", "shallow"])
    p.add_argument("--rounds", nargs="+", type=int, default=list(range(1, 9)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="random seeds; one run per seed")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--redo", action="store_true", help="retrain runs that already exist")
    p.add_argument("--looped", action="store_true", help="train looped networks")
    p.add_argument("--threads", type=int, default=0, help="CPU threads per run (0 = PyTorch default)")
    p.add_argument("--jobs", type=int, default=1, help="runs to train at the same time")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    args = p.parse_args()

    if not (args.data / "train.jsonl").exists():
        sys.exit(f"{args.data}/train.jsonl not found. Run: python scripts/make_dataset.py")

    configs = [
        TrainConfig(
            rounds=k, design=d, tied=args.looped, seed=seed, epochs=args.epochs,
            data_dir=str(args.data),
        )
        for seed in args.seeds
        for d in args.designs
        for k in args.rounds
    ]
    started = time.time()
    short = []
    todo = []
    for config in configs:
        if (args.out / config.name / "metrics.json").exists() and not args.redo:
            print(f"{config.name}: already done, skipping")
        else:
            todo.append((config, args.out, args.threads))

    if args.jobs > 1:
        pool = multiprocessing.get_context("spawn").Pool(args.jobs)
        finished = pool.imap_unordered(run_one, todo)
    else:
        pool, finished = None, map(run_one, todo)

    for number, (name, within, best_epoch, seconds) in enumerate(finished, start=1):
        print(
            f"[{number}/{len(todo)}] {name}: accuracy within reach {100 * within:.2f}%, "
            f"best epoch {best_epoch} ({seconds:.0f} s)",
            flush=True,
        )
        if within < BAR:
            short.append(name)
            print(f"    WARNING: below {100 * BAR:.0f}% within reach. This run has not finished learning.")
    if pool:
        pool.close()
        pool.join()
    if short:
        print(f"\nNot converged: {', '.join(short)}. Retrain those with more epochs and --redo.")
    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes. Next: python scripts/plot_staircase.py")


if __name__ == "__main__":
    main()
