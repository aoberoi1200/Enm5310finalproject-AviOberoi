"""Train the table reader: one round, reading an Armstrong relation.

Each problem's FD set is first turned into its Armstrong relation, a small
example table that satisfies exactly the FDs that follow from the set. The
network sees that table in place of the FDs.

Usage:
    python scripts/train_table.py                       #both designs, seeds 0-4
    python scripts/train_table.py --designs shallow --seeds 0
    python scripts/train_table.py --threads 4
    python scripts/train_table.py --aggregate sum       #the sum-aggregation variant

Designs:
    mixed    train on problems of every depth
    shallow  train only on problems of depth at most 1

Each run is saved under runs/tablemax_<design>_seed<seed>/, or
runs/table_<design>_seed<seed>/ for sum. Runs that already exist are
skipped; use --redo to train them again.
Next: python scripts/analyze_table.py
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  #noqa: E402

from fdclosure.dataset import load_jsonl  #noqa: E402
from fdclosure.table_model import collate_tables  #noqa: E402
from fdclosure.train import format_scores  #noqa: E402
from fdclosure.train_table import SHALLOW_DEPTH, TableConfig, save_table_run, train_table  #noqa: E402

BAR = 0.98


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", nargs="+", choices=["mixed", "shallow"], default=["mixed", "shallow"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=0, help="0 = 15 for mixed, 60 for shallow")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--aggregate", choices=["max", "sum"], default="max",
                   help="how messages are combined; runs are saved as tablemax_... or table_...")
    p.add_argument("--redo", action="store_true", help="retrain runs that already exist")
    p.add_argument("--threads", type=int, default=4, help="CPU threads")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    args = p.parse_args()

    if not (args.data / "train.jsonl").exists():
        sys.exit(f"{args.data}/train.jsonl not found. Run: python scripts/make_dataset.py")
    torch.set_num_threads(args.threads)

    configs = [
        TableConfig(design=d, seed=s, epochs=args.epochs, hidden=args.hidden, aggregate=args.aggregate)
        for s in args.seeds for d in args.designs
    ]
    todo = []
    for config in configs:
        if (args.out / config.name / "metrics.json").exists() and not args.redo:
            print(f"{config.name}: already done, skipping")
        else:
            todo.append(config)
    if not todo:
        print("Nothing to train. Next: python scripts/analyze_table.py")
        return

    started = time.time()
    print("Building the Armstrong relation for every problem...", flush=True)
    train_data = collate_tables(load_jsonl(args.data / "train.jsonl"))
    val_data = collate_tables(load_jsonl(args.data / "val.jsonl"))
    rows = train_data.row_mask.sum(dim=1)
    print(
        f"{len(train_data):,} training tables in {time.time() - started:.0f} s: "
        f"{rows.mean():.1f} rows on average, {int(rows.min())} to {int(rows.max())}.",
        flush=True,
    )

    short = []
    for number, config in enumerate(todo, start=1):
        began = time.time()
        model, record = train_table(config, train_data, val_data, log=lambda _: None)
        save_table_run(model, record, args.out)
        overall = record["val_accuracy_all_depths"]
        print(
            f"\n[{number}/{len(todo)}] {config.name}: accuracy over depths 1-8 {100 * overall:.2f}%, "
            f"best epoch {record['best_epoch']} ({time.time() - began:.0f} s)"
        )
        scores = format_scores(record["val_by_depth"], SHALLOW_DEPTH if config.design == "shallow" else 99)
        print(scores.replace(f"--- beyond {SHALLOW_DEPTH} rounds ---", "--- deeper than it trained on ---"),
              flush=True)
        if overall < BAR:
            short.append(config.name)
            print(f"    WARNING: below {100 * BAR:.0f}%. This run has not finished learning.")
    if short:
        print(f"\nNot converged: {', '.join(short)}. Retrain those with more --epochs and --redo.")
    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes. Next: python scripts/analyze_table.py")


if __name__ == "__main__":
    main()
