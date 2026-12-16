# Fewer user errors can lead to more wrong returns

![L and R users can answer correctly and still receive A. At a true error rate of 2%, the first two rounds alone exceed the 10% error limit.](two_questions.svg)

[Download the interactive version](two_questions.html) and open it in a browser. Switch between **5%, 2% and 0%** to update the branches and calculations. The algorithm always uses 5%.

**Read the green paths first.** An R user answers right and immediately gets A. An L user answers left twice and also gets A. Both users answered truthfully. The first answer shared by A and R makes A just likely enough to stop. On the second path, the last answer favors both L and A over R, so A crosses the threshold again.

Multiply the probabilities along a path, then add the two paths ending in a wrong return. At a true error rate of 2%, this gives 0.9804 for either group. Counting only these paths bounds overall accuracy from above by **89.80384%**. The left-then-right branch continues and can produce additional mistakes.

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
