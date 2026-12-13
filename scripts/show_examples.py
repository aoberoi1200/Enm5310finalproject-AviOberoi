"""Print a few small instances with their closures, for checking by hand.

Usage:
    python scripts/show_examples.py            # 5 examples, seed 0
    python scripts/show_examples.py 10 42      # 10 examples, seed 42
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fdclosure.generate import format_instance, random_instance  # noqa: E402


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = random.Random(seed)
    for i in range(1, count + 1):
        inst = random_instance(rng, n_attrs=6, n_fds=6, max_lhs=2, max_start=2)
        print(f"--- Example {i} ---")
        print(format_instance(inst))
        print()


if __name__ == "__main__":
    main()
