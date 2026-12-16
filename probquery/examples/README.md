# Fewer user errors can lead to more wrong returns

The algorithm assumes a **5%** error rate and returns a tuple once its estimated probability reaches **90%**. Suppose users actually err only **2%** of the time. Does accuracy still reach 90%?

**No. Two ways to return the wrong tuple already account for 10.19616% of users and answer histories.**

## Two questions on a line

Group users by where their best tuple lies. Only the middle group wants tuple A.

| Group | Share of users | Truthful answer to Q1 | Truthful answer to Q2 |
|---|---:|---|---|
| L | 0.48% | Left | Left |
| A | 89.60% | Right | Left |
| R | 9.92% | Right | Right |

Q1 separates **L** from **A and R**. Only a left answer leads to Q2, which separates **L and A** from **R**.

- **An R user answers right.** The answer is correct, but it fits A just as well. A rises from 89.60% to **90.01%**. The algorithm returns A immediately.
- **An L user answers left twice.** The first answer lowers A to **82.47%**. The second answer favors both L and A over R. A rebounds to **90.28%**. The algorithm returns A again.

If everyone answers correctly, all L and R users get the wrong tuple. Together they make up **10.40%** of users. An occasional mistake can send a user down the remaining branch, left then right, where the algorithm asks more questions.

## The 2% calculation

With independent errors, each truthful answer has probability 0.98 and each mistake has probability 0.02.

| Group | Right on Q1 | Left on both questions | Either early return |
|---|---:|---:|---:|
| R | 0.98 | 0.02 × 0.02 | 0.9804 |
| L | 0.02 | 0.98 × 0.98 | 0.9804 |

Both early returns are wrong for these groups. Even if every later return is correct, the wrong-return probability is at least

**(9.92% + 0.48%) × 0.9804 = 10.19616%.**

Accuracy is therefore at most **89.80384%**. At a true rate of 5%, the assumed probabilities match the model and the 90% threshold gives at least 90% accuracy over users and answers with unlimited rounds. Knowing only that the error rate is *at most* 5% does not give the same guarantee.

This is the group meeting example with the restricted question pool. The report's two-dimensional solver considers all adjacent boundaries and can choose a different first question. [Appendix C](../scripts/audit_uniform_prior_99_20261216.py) verifies the related three-dimensional construction with a 99% target.

<details>
<summary>Reproduce the posterior probabilities and question order</summary>

Use the initial percentages as weights. Each answer multiplies agreeing weights by 0.95 and disagreeing weights by 0.05. Divide A's weight by the sum of all three.

| Answers | L weight | A weight | R weight | Probability of A |
|---|---:|---:|---:|---:|
| Right | 0.024 | 85.12 | 9.424 | 90.01% |
| Left | 0.456 | 4.48 | 0.496 | 82.47% |
| Left, left | 0.4332 | 4.256 | 0.0248 | 90.28% |

Run [check_90.py](check_90.py) with Python 3. It constructs 653 two-dimensional tuples under a uniform prior, scores pairs among the top 32 candidates plus past questions, and checks both selected cuts and the progress guard using exact arithmetic. The three groups summarize the resulting intervals.

</details>

Other examples include the [130-ranking calculation](rankings_130.md) and the [interactive 162-ranking example](counterexample_162.html).
