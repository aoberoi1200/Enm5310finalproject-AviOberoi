# Rules or Tables? Where the Depth Limit of Learned Attribute Closure Comes From

**Does a network's depth limit on functional dependencies belong to the problem, or to the way it is written down?**

Avi Oberoi · Final project for ENM 5310: Data-driven Modeling and Probabilistic Scientific Computing · University of Pennsylvania, Fall 2026

**Report:** [report/rules_or_tables.pdf](report/rules_or_tables.pdf) · **Lean proofs:** [formal/FDClosure.lean](formal/FDClosure.lean)

---

## The question

Learned models increasingly stand in for exact, step-by-step procedures. A model with a fixed number of layers can only carry out so many steps, so on a problem that needs more, it has to fail. This project studies that failure on a problem where the failure point is known in advance, and asks three things:

1. Where exactly does a fixed-depth network stop working?
2. Does it know? In particular, do several independently trained copies disagree where they are wrong?
3. Is the limit a property of the problem, or of the form in which the problem is given to the network?

## What we found

- **A network with $K$ rounds gets every derivable attribute up to depth $K$ right, and its first misses come at depth $K+1$.** Trained on shallow problems only, it misses every deeper attribute; trained on every depth, it recovers some of them at the cost of false positives. A locality argument shows that no training removes the limit: after $K$ rounds an attribute has only seen what lies within $K$ rule applications of it, so two inputs that differ only farther away get the same answer even when their correct answers differ.
- **Copies of the network largely agree beyond their reach, even when they are wrong.** Trained on every depth, each copy gives nearly the same hedged, calibrated probability, so most of the uncertainty sits in each network's own output. The disagreement between copies is small, yet it still ranks the ensemble's errors almost as well as the total uncertainty does (AUROC 0.71 to 0.99 against 0.79 to 0.99). Trained on shallow problems only, every copy is confidently wrong and neither measure reliably flags the errors.
- **The limit belongs to the form of the input.** Given the same dependency set as a table (its Armstrong relation) in place of a list of rules, a network with a single round is correct at every depth, including when it has only ever trained on problems of depth 1.

![Accuracy by attribute depth for rule readers with K rounds and the one-round table reader](report/figures/accuracy_by_depth.png)

Each row is a network and each column a depth. Rule readers are exact up to the staircase and fail past it; the table reader (bottom row) is exact everywhere. The price is the table itself: in the worst case an Armstrong relation is exponentially larger than the rules, so the work moves into building it.

## The problem

Given a set of attributes $R$, a set of functional dependencies $F$, and a starting set $X \subseteq R$, the **closure** $X^+$ is everything derivable from $X$ using $F$. It is computed by forward chaining: in each round, every dependency whose left side is already derived adds its right side. The **depth** of an attribute is the round in which it first appears.

For example, with $F = \{A \to B,\; B \to C\}$ and $X = \{A\}$, the closure is $X^+ = \{A, B, C\}$: $B$ has depth 1 and $C$ has depth 2.

Closure makes a clean test case. Exact answers are cheap to compute, so every prediction can be checked, and difficulty is a single dial: depth.

## Approach

1. **Task.** For each attribute $A$, the model outputs $p_\theta(A)$, the probability that $A \in X^+$, trained with cross-entropy against exact labels.
2. **Models.** A message-passing network on the graph of attributes and dependencies, where one round of message passing mirrors one round of rule application. A fixed $K$-round model is compared with a looped model that repeats one round until its predictions stop changing.
3. **Experiments.** Two designs, run on the same data:
   - *Mixed depths.* Train models with $K = 1, 2, 3, \dots$ rounds on problems of every depth, and grade each at every depth. A $K$-round model cannot reach past depth $K$ however it is trained, so this locates each model's breaking point.
   - *Shallow only.* Train on problems of depth at most $K$ and test on deeper ones the model has never seen.
4. **Uncertainty.** An ensemble of 5 independently trained models, with two measures: the uncertainty of the averaged prediction and the disagreement between copies. Accuracy, calibration, and both measures are reported as a function of depth.
5. **Rules against a table.** The same dependency set can be handed to a network in a second form: its **Armstrong relation**, a small example table that satisfies exactly the dependencies that follow from $F$. From the table, $A \in X^+$ exactly when every pair of rows that agrees on $X$ also agrees on $A$, which needs no chaining. This test is classical (Kautz, Kearns and Selman, 1993). A one-round network that reads the table is compared with the $K$-round networks that read the rules. Training problems start from one or two attributes; the table reader is also tested on starting sets of up to eight, and every network on eleven kinds of dependency sets unlike the training data.

## Dataset

Every instance has 16 attributes and exactly 20 functional dependencies, so shallow and deep instances differ in depth and not in size. Counts alone do not give the label away: on the test set, always guessing the majority label is right 59.2% of the time, a lookup on the number of dependencies that derive the attribute 68.5%, and that count together with the size of the starting set 69.5%. The labels themselves come from exact forward chaining.

Random rule sets are mostly shallow: about 40% of random instances derive nothing, and about 1 in 350 reaches depth 8. The dataset is balanced by rejection sampling so that every depth from 0 to 8 has the same number of instances: 2,000 per depth, 18,000 in all.

![Depth of instances under plain random sampling and after balancing](figures/depth_histogram.png)

Every split holds every depth. A depth cut-off can be applied when loading, so the same files serve both experimental designs and every choice of $K$.

## Status

| Part | State |
| --- | --- |
| Exact closure, instance generator, depth-balanced dataset | Done, tested |
| Rule readers ($K = 1$ to $8$, both designs, five seeds each) | Trained and scored |
| Table readers (max and sum, both designs, five seeds each) | Trained and scored |
| Ensemble analysis: uncertainty, detection, calibration | Done; results in `results/` |
| Larger starting sets and eleven shifted dependency sets | Done; results in `results/` |
| Lean 4 proofs of both theorems and the one-round network | Done; `formal/FDClosure.lean` compiles with no `sorry` |
| Report | Final: `report/rules_or_tables.pdf`; source in `report/` |

## Quickstart

Requires Python 3.10 or newer.

```
pip install -r requirements.txt
python scripts/show_examples.py      #print small instances with their closures
python scripts/make_dataset.py       #build the depth-balanced dataset, about a minute
python scripts/overfit_check.py      #sanity check: the network memorizes 32 problems
python scripts/train.py --rounds 3                    #train on every depth
python scripts/train.py --rounds 3 --design shallow   #train on depth <= 3 only
python scripts/benchmark.py          #find the fastest thread count for this machine
python scripts/sweep.py              #train rounds 1-8 for both designs
python scripts/train.py --rounds 3 --design shallow --looped   #looped network
python scripts/plot_staircase.py     #plot accuracy by depth for every network
python scripts/sweep.py --seeds 1 2 3 4               #four more copies of every network
python scripts/analyze_ensemble.py   #score the five-copy ensembles on the test problems
python scripts/plot_uncertainty.py   #plot uncertainty by depth and calibration
python scripts/train_table.py        #train the one-round table reader, five copies
python scripts/analyze_table.py      #score the table reader on the test problems
python scripts/train_table.py --aggregate sum     #the same reader with sums in place of maxima
python scripts/analyze_table.py --aggregate sum   #score the sum readers
python scripts/plot_readers.py       #plot the rule readers against the table reader
python scripts/check_start_sizes.py  #ask about starting sets larger than any seen in training
python scripts/check_shifts.py       #test on dependency sets unlike the training data
python scripts/check_shallow_confidence.py  #per-attribute confidence of shallow-trained readers beyond reach
python scripts/check_reach_and_rounds.py   #train/test dependency-set overlap, accuracy by depth on shifted sets, looped reader's rounds
python scripts/check_baselines.py    #count baselines next to each ensemble's overall accuracy
python scripts/make_report_figures.py  #rebuild the report's figures and tables from results/
python -m pytest                     #run the tests
```

The files in `results/` are committed, so `make_report_figures.py` rebuilds every figure and table in `report/` from a fresh clone, without torch and without retraining.

`make_dataset.py` writes `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl`, and `figures/depth_histogram.png`, and prints the shortcut check. The dataset is seeded and not committed; rebuild it with the command above.

`show_examples.py` takes an optional count and seed: `python scripts/show_examples.py 10 42`.

To re-check the proofs, paste `formal/FDClosure.lean` into the Lean 4 web editor at [live.lean-lang.org](https://live.lean-lang.org), which loads Mathlib. It should report no errors and no warnings, and the `#print axioms` lines at the end should list only the three standard axioms. The file was last checked there on 8 December 2026 with Lean v4.37.0-rc2. The repository carries no Lean toolchain files, so a local check needs a Mathlib project around the file.

## Repository layout

| Path | Contents |
| --- | --- |
| `fdclosure/closure.py` | Exact closure by forward chaining, with each attribute's depth |
| `fdclosure/generate.py` | Random instances: dependencies, a starting set, and the exact answer |
| `fdclosure/dataset.py` | Depth balancing, train/val/test split, saving and loading |
| `fdclosure/model.py` | The message-passing network, batching, loss, and accuracy |
| `fdclosure/train.py` | Training loop for both designs and per-depth scoring |
| `fdclosure/ensemble.py` | Ensemble predictions, total uncertainty and disagreement, AUROC, calibration |
| `fdclosure/armstrong.py` | Closed sets, meet-irreducible closed sets, and the Armstrong relation of a dependency set |
| `fdclosure/table_model.py` | The one-round network that reads an Armstrong relation, with max or sum aggregation |
| `fdclosure/train_table.py` | Training loop for the table reader |
| `fdclosure/shifts.py` | Generators for dependency sets unlike the training data |
| `fdclosure/evaluate.py` | Finds the trained networks in `runs/` and scores them on any set of problems |
| `fdclosure/plots.py` | Shared drawing code for the figures |
| `fdclosure/shortcuts.py` | Shortcut check: how well simple counts predict the label |
| `report/` | The report: `rules_or_tables.pdf`, and its source: `main.tex`, one file per section in `sections/`, `references.bib`, and the figures and tables that `make_report_figures.py` writes. Build with `latexmk -pdf main.tex` |
| `formal/FDClosure.lean` | Lean 4 (Mathlib) statements and machine-checked proofs of both theorems and the one-round network: closure from the table, and the depth limit of rule readers |
| `scripts/make_dataset.py` | Builds the dataset, plots the depth histogram, runs the shortcut check |
| `scripts/overfit_check.py` | Trains the network on 32 problems until it gets all of them right |
| `scripts/train.py` | Trains one network, prints its scores at every depth, saves it under `runs/` |
| `scripts/benchmark.py` | Times training at several thread counts and estimates the sweep's duration |
| `scripts/sweep.py` | Trains one network per number of rounds, for one or both designs |
| `scripts/plot_staircase.py` | Draws accuracy (or mean predicted probability) by depth for every network |
| `scripts/analyze_ensemble.py` | Scores each five-copy ensemble at every depth; writes `results/ensemble_test.json` |
| `scripts/plot_uncertainty.py` | Draws uncertainty by depth and the reliability diagrams |
| `scripts/train_table.py` | Builds the Armstrong relations and trains the table reader |
| `scripts/analyze_table.py` | Scores the table-reader ensembles; writes `results/tablemax_test.json`, or `results/table_test.json` for sum |
| `scripts/plot_readers.py` | Draws the rule readers and the table reader side by side |
| `scripts/check_start_sizes.py` | Re-asks the test problems with starting sets of 1 to 8 attributes; writes `results/start_sizes_test.json` |
| `scripts/check_shallow_confidence.py` | For each shallow-trained rule reader, the largest probability, total uncertainty and disagreement on any single attribute beyond its reach; writes `results/shallow_beyond_reach.json` |
| `scripts/check_reach_and_rounds.py` | Three checks behind statements in the report: whether any validation or test dependency set also occurs in training, the deepest rule reader's accuracy by attribute depth on the chain, ring and wide-left-side sets, and how many rounds the looped reader runs before it stops; writes `results/reach_and_rounds.json` |
| `scripts/check_baselines.py` | Count baselines on the test set next to each ensemble's overall accuracy, read from `results/`, and the best count baseline refitted on the training instances of depth at most 1; writes `results/count_baselines.json`. Needs the dataset but no trained networks |
| `scripts/make_report_figures.py` | Draws the report's figures (accuracy and uncertainty by depth, plus a depth histogram and a calibration plot not used in the 10-page report) and writes its three tables from `results/`, into `report/figures/` and `report/tables/` |
| `scripts/check_shifts.py` | Tests every trained network on shifted dependency sets (longer left sides, more or fewer FDs or attributes, chains, cycles); writes `results/shifts.json` |
| `scripts/show_examples.py` | Prints small instances for checking closures by hand |
| `tests/test_closure.py` | Hand-worked cases, plus randomized checks against an independent linear-time closure |
| `tests/test_dataset.py` | Balancing, splitting, save/load round trip, and the shortcut check |
| `tests/test_train.py` | Training, per-depth scoring, and reproducibility on a tiny dataset |
| `tests/test_ensemble.py` | Entropy, disagreement, AUROC, and calibration on cases with known answers |
| `tests/test_armstrong.py` | The table satisfies exactly the implied dependencies; closure read off it matches chaining |
| `tests/test_table_model.py` | Batching, padding, reordering, and hand-set weights that compute the closure in one round |
| `tests/test_shifts.py` | Every shift yields valid, exactly solved problems and changes what it claims to |
| `tests/test_model.py` | Batching, padding, relabelling, and the $K$-round locality limit |

## References

- W. W. Armstrong, "Dependency structures of data base relationships," *Proc. IFIP Congress*, 1974.
- C. Beeri, M. Dowd, R. Fagin, and R. Statman, "On the structure of Armstrong relations for functional dependencies," *Journal of the ACM* 31(1), 1984.
- C. Beeri and P. A. Bernstein, "Computational problems related to the design of normal form relational schemas," *ACM TODS* 4(1), 1979.
- H. A. Kautz, M. J. Kearns, and B. Selman, "Reasoning with characteristic models," *Proc. AAAI-93*, 1993.
- S. Rudolph, "Using FCA for encoding closure operators into neural networks," *ICCS 2007*, LNAI 4604, 2007.
- A. Loukas, "What graph neural networks cannot learn: Depth vs width," *ICLR*, 2020.
- W. Merrill and A. Sabharwal, "The parallelism tradeoff: Limitations of log-precision transformers," *TACL* 11, 2023.
- E. Vompa and T. Tammet, "The scaling properties of implicit deductive reasoning in transformers," arXiv:2605.04330, 2026.
- B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," *NeurIPS*, 2017.
- Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," *NeurIPS*, 2019.
