"""Sanity check: can the network memorize a handful of problems?

Trains a K-round network on 32 problems of depth at most K, with no held-out
data, until it gets every one of them right. A network that cannot do this
has a bug; one that can is ready for real training. This says nothing about
how well it generalizes.

Usage:
    python scripts/overfit_check.py
    python scripts/overfit_check.py --rounds 5 --count 64
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.model import ClosureNet, accuracy, collate, loss_fn  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rounds", type=int, default=3, help="K: rounds of message passing")
    p.add_argument("--count", type=int, default=32, help="number of problems to memorize")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--steps", type=int, default=3000, help="give up after this many steps")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "train.jsonl")
    args = p.parse_args()

    if not args.data.exists():
        sys.exit(f"{args.data} not found. Run: python scripts/make_dataset.py")

    torch.manual_seed(args.seed)
    instances = load_jsonl(args.data, max_depth=args.rounds)[: args.count]
    batch = collate(instances)
    model = ClosureNet(rounds=args.rounds, hidden=args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(
        f"Memorizing {len(instances)} problems of depth <= {args.rounds} "
        f"with a {args.rounds}-round network "
        f"({sum(p.numel() for p in model.parameters()):,} parameters)."
    )
    print(f"{'step':>6} {'loss':>10} {'accuracy':>9}")

    for step in range(1, args.steps + 1):
        logits = model(batch)
        loss = loss_fn(logits, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc = accuracy(logits, batch)
        if step == 1 or step % 50 == 0 or acc == 1.0:
            print(f"{step:>6} {loss.item():>10.4f} {100 * acc:>8.1f}%")
        if acc == 1.0:
            print(f"\nPASS: every problem memorized after {step} steps.")
            return

    print(f"\nFAIL: not memorized after {args.steps} steps (accuracy {100 * acc:.1f}%).")
    sys.exit(1)


if __name__ == "__main__":
    main()
