# ProbQuery

ProbQuery identifies a user's best tuple through pairwise comparisons. This repository contains the code and worked examples for *Further Advances on Interactive Best-Tuple Retrieval with Error-prone Users*.

## Start here

- [Two questions on a line](probquery/examples/README.md) shows how a 90% accuracy target can fail when users make fewer mistakes than assumed.
- [Implementation and setup](probquery/README.md) covers the two-dimensional solver, the high-dimensional interaction loop and geometric stopping checks.
- [Interactive example](probquery/examples/counterexample_162.html) follows two truthful answers that lead to a wrong return. Download the HTML file and open it in a browser. It works offline.
- [Appendix C verification](probquery/scripts/audit_uniform_prior_99_20261216.py) checks the separate uniform-prior example using exact arithmetic.

## Quick start

From the repository root, use Python 3 with NumPy installed.

```sh
cd probquery
python3 demo.py
python3 src/EntQuery/unified/tests/test_unified_core.py
python3 scripts/audit_uniform_prior_99_20261216.py
```

The demo uses a small, explicitly enumerated prior. Both sessions return tuple 1. The no error session asks two questions, and the random error session asks three given the scripted answers.

## Question selection

With no error, ProbQuery ranks questions by the expected number of candidates eliminated. With random error, it ranks them by the expected probability mass transferred between candidates. In higher dimensions, a progress check can replace the proposed question with a comparison of the two most likely candidates.

## Scope and earlier work

The [report release](probquery/) contains the algorithm core, examples and tests. Benchmark datasets, user histories, the archived sampling server and third-party baseline programs are excluded. The timing experiments require those additional resources.

The repository retains its original EntQuery name. The [earlier certified implementation](certified/README.md), root build scripts and older experimental sources document earlier versions. Use the code under [probquery/](probquery/) for the report.
