# Two correct answers lead to a wrong return

The user prefers **B₁**. The algorithm allows for a 5% chance of error in each answer and stops at 99% confidence. Watch what happens when the user answers both questions correctly.

| Question | User's answer | An A user would choose | A B₁ user would choose |
|---|---|---|---|
| A or P₁ | P₁ | A | P₁ |
| K or B₁ | B₁ | B₁ | B₁ |

The first answer favors B₁ over A by a factor of 19 (0.95 / 0.05). But A started with 95.548% of the prior probability and B₁ with just 0.034%. Even after that answer, A is still about 148 times as likely as B₁.

**The second answer rules against most other users while leaving the odds between A and B₁ unchanged.** A now has 99.055% of the probability. The algorithm returns A.

## The overall error exceeds 1%

One wrong return alone would be consistent with 99% accuracy. Here, 36 different user types, B₁ through B₃₆, all receive A when they answer truthfully. Together they account for 36 × 0.034% = **1.224%** of users.

Even if each answer independently has a 1% chance of error, these users sometimes give only correct answers. Counting just those paths gives a wrong-return probability of **at least 1.01189%**. So using 5% as the error rate when it is only an upper bound can miss the 99% accuracy target.

This example uses the earlier top-32 selection rule without the progress guard and a discrete prior over 130 rankings. The [162-ranking example](counterexample_162.html) includes the guard. Appendix C of the report treats a uniform prior separately.

<details>
<summary>Check the numbers and the question order</summary>

Each row describes users by their best tuple. Unspecified group members follow increasing index order.

| Type | Prior per type | Preference, best first |
|---|---:|---|
| A | 95.548% | A, all B, K, all P |
| Pᵢ | 0.035% | Pᵢ, A, K, all B, remaining P |
| Bᵢ | 0.034% | Bᵢ, Pᵢ, A, K, remaining B, remaining P |
| K | 0.036% | K, A, all B, all P |

There are 64 indices in each group. With one coordinate unit vector per tuple, assigning weights 130 down to 1 in each ranking and normalizing gives these preferences.

Initially the 32 most probable tuples are A, K and P₁ through P₃₀. No B tuple is available. For each pair let s be the probability of preferring the first tuple before answer errors. Each type has one ranking, so the score is 1.8s(1−s). We maximize it over pairs among the current top 32 and all previously asked pairs. Ties within 10⁻¹⁰ use the first pair in ID order (A, P group, K, B group).

A versus P₁ wins the first tie. After P₁ is chosen, B₁ enters the pool and K versus B₁ scores highest. Give each agreement a weight multiplier of 19 and each disagreement a multiplier of 1. A and P₁ agree once each, B₁ twice, and all remaining types zero times. In units of 1/100000 the posterior for A is

    95548 × 19 / (95548 × 19 + 35 × 19 + 34 × 19² + 4383)
    = 907706 / 916367 ≈ 99.055%.

The 36 wrong paths have lengths 2 through 36, with length 36 occurring twice. For a path of length t, the probability of no mistakes is 0.99ᵗ at a true error rate of 1%. Summing 0.00034 × 0.99ᵗ over these paths gives 0.01011891157.

Run [check_130.py](check_130.py) with Python 3 to reproduce the choices and exact probability checks. The script enumerates every type's truthful path. It uses no random samples.

</details>
