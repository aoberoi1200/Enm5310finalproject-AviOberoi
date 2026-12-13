"""Three checks behind statements in the report.

    python scripts/check_reach_and_rounds.py

1. Dependency sets: how many validation and test instances have a set of
   dependencies that also occurs in training.
2. Reach: accuracy of the deepest rule reader trained on every depth, by
   attribute depth, on the chain, the ring and the two wide-left-side sets.
3. Rounds: how many rounds the looped rule reader runs before its
   predictions stop changing, and whether it ever hits its cap.

Writes results/reach_and_rounds.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.ensemble import available_seeds, load_model, member_probabilities  # noqa: E402
from fdclosure.model import collate  # noqa: E402
from fdclosure.shifts import SHIFTS, sample  # noqa: E402
from fdclosure.train import TrainConfig  # noqa: E402

MAX_ROUNDS = 32  # the looped reader's cap, as in ClosureNet.run_to_fixpoint


def overlap(data_dir: Path) -> dict:
    train = {frozenset(i.fds) for i in load_jsonl(data_dir / "train.jsonl")}
    out = {"training_dependency_sets": len(train)}
    for split in ("val", "test"):
        instances = load_jsonl(data_dir / f"{split}.jsonl")
        out[split] = {"instances": len(instances),
                      "dependency_set_seen_in_training": sum(frozenset(i.fds) in train for i in instances)}
    return out


def by_depth(runs: Path, rounds: int, instances) -> dict:
    data = collate(instances)
    with torch.no_grad():
        members = member_probabilities(runs, "mixed", rounds, data)
    right = (members.mean(dim=0) > 0.5) == (data.label > 0.5)
    scored = data.start == 0
    out = {}
    for d in [-1] + list(range(1, int(data.depth.max()) + 1)):
        mask = (data.depth == d) & scored
        if mask.any():
            out["not derivable" if d < 0 else str(d)] = {
                "attributes": int(mask.sum()), "right": int(right[mask].sum())}
    return out


def looped_rounds(model, instances, batch_size: int = 1024) -> dict:
    """Rounds run per batch (as in the reported scores) and per single instance."""
    per_batch = []
    with torch.no_grad():
        for i in range(0, len(instances), batch_size):
            per_batch.append(model.run_to_fixpoint(collate(instances[i:i + batch_size]), MAX_ROUNDS)[1])
        single = [model.run_to_fixpoint(collate([q]), MAX_ROUNDS)[1] for q in instances]
    return {"rounds_per_batch": per_batch, "most_rounds_single_instance": max(single),
            "instances_at_cap": sum(r >= MAX_ROUNDS for r in single), "instances": len(instances)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--count", type=int, default=500, help="problems per shifted set, as in check_shifts.py")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "reach_and_rounds.json")
    args = p.parse_args()
    out: dict = {"dependency_sets": overlap(args.data)}
    print("dependency sets shared with training:", out["dependency_sets"])

    rounds = max((k for k in range(1, 33) if available_seeds(args.runs, "mixed", k)), default=0)
    out["rule_reader"] = {"rounds": rounds, "by_depth": {}}
    for name in ("chain", "cycle", "left sides 1-4", "left sides 3-4"):
        scores = by_depth(args.runs, rounds, sample(name, args.count, args.seed))
        out["rule_reader"]["by_depth"][name] = scores
        print(f"\nrule reader, K = {rounds}, on '{name}': right / attributes by depth")
        print("  " + "  ".join(f"{d}: {s['right']}/{s['attributes']}" for d, s in scores.items()))

    out["looped"] = {}
    for k in range(1, 33):
        if not available_seeds(args.runs, "shallow", k, tied=True):
            continue
        name = TrainConfig(rounds=k, design="shallow", tied=True, seed=0).name
        model = load_model(args.runs / name)
        sets = {"test": load_jsonl(args.data / "test.jsonl")}
        sets.update({shift: sample(shift, args.count, args.seed) for shift in SHIFTS})
        out["looped"][name] = {label: looped_rounds(model, inst) for label, inst in sets.items()}
        print(f"\n{name}: rounds before predictions stop changing (cap {MAX_ROUNDS})")
        for label, r in out["looped"][name].items():
            print(f"  {label:<16} per batch {r['rounds_per_batch']}, most for one instance "
                  f"{r['most_rounds_single_instance']}, at cap {r['instances_at_cap']}/{r['instances']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
