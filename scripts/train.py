"""Train one network and score it at every depth.

Usage:
    python scripts/train.py --rounds 3                    #mixed depths
    python scripts/train.py --rounds 3 --design shallow   #depth <= 3 only
    python scripts/train.py --rounds 3 --seed 1

Designs:
    mixed    train on problems of every depth, the default
    shallow  train only on problems of depth at most --rounds

Scores are computed on the validation file. Each run is saved under
runs/<design>_K<rounds>_seed<seed>/ as model.pt and metrics.json.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.train import TrainConfig, format_scores, save_run, train  #noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rounds", type=int, required=True, help="K: rounds of message passing")
    p.add_argument("--design", choices=["mixed", "shallow"], default="mixed")
    p.add_argument("--looped", action="store_true", help="reuse one round's weights every round")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 for the PyTorch default")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    args = p.parse_args()

    if not (args.data / "train.jsonl").exists():
        sys.exit(f"{args.data}/train.jsonl not found. Run: python scripts/make_dataset.py")

    config = TrainConfig(
        rounds=args.rounds,
        design=args.design,
        tied=args.looped,
        hidden=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        data_dir=str(args.data),
    )
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    started = time.time()
    model, record = train(config)
    run_dir = save_run(model, record, args.out)

    print(f"\nValidation scores by attribute depth ({time.time() - started:.0f} s of training):")
    print(format_scores(record["val_by_depth"], config.rounds))
    within = record["val_accuracy_within_reach"]
    print(f"\nAccuracy on depths 1 to {config.rounds} (within reach): {100 * within:.2f}%")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
