# ProbQuery

Source and worked examples for the CSIT6910A report on interactive best tuple retrieval.

## Start here

[Two questions on a line](examples/README.md) explains the 90% accuracy counterexample from the group meeting. [Check the calculation](examples/check_90.py) with standard Python.

[Download the interactive example](examples/counterexample_162.html) and open it locally in a browser. Select each answer in turn. The slider changes the true error rate while the algorithm keeps using 5%. The example uses a discrete prior on 162 rankings. The separate proof in Appendix C uses a uniform prior on the three-dimensional simplex.

Run these commands from the probquery directory with Python 3 and NumPy installed.

```sh
python3 demo.py
python3 scripts/audit_uniform_prior_99_20261216.py
python3 scripts/audit_mass_guard_monotonicity_20261121.py
python3 src/EntQuery/unified/tests/test_unified_core.py
```

The first audit needs only standard Python. It verifies the database construction, both question selections, the progress guard, the stopping histories and an accuracy upper bound of 98.980384% at a true error rate of 2%. The second audit writes a certificate for the HTML example under results/.

## Algorithm code

- [Exact two-dimensional implementation](src/EntQuery/exact2d/probquery2d.cpp) includes the input format at the top of the source file. Compile with `c++ -O2 -std=c++17 src/EntQuery/exact2d/probquery2d.cpp -o probquery2d`.
- [Question selection and interaction loop](src/EntQuery/unified/entquery_unified.py) includes earlier research variants. See [demo.py](demo.py) for the report settings. The no error rule ranks expected eliminations. The random error rule uses the mass score with the progress guard, scale 0.01, and up to 32 candidates for new pairs.
- [Geometric stopping test](src/EntQuery/certified/python/entquery_geometry_nd_certificate.py) uses NumPy, SciPy and the [native geometry helper](src/EntQuery/certified/native/geometry6_exact.cpp) with GMP.

The demo uses an explicitly enumerated finite prior and a fixed sequence of truthful answers. It illustrates both rules without the benchmark sampler. This source release excludes the archived sampling server, benchmark data, user traces and third-party baseline programs. It does not reproduce the timing measurements.
