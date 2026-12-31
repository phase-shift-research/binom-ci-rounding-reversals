# Endpoint Rounding Reverses Binomial Confidence Interval Rankings Under the Interval Score

**Author:** Kenji Sato（phase-shift-research (independent)） · X: [@ks_iq404](https://x.com/ks_iq404)  
**Date:** 2026-12-30  
**License:** MIT (code, see `LICENSE`), CC BY 4.0 (text, tables, and result JSON files, see `LICENSE-DATA.txt`)  
**External data:** None (0 bytes; exact and numerical computations from binomial definitions)

## Summary

Hofer and Held (2022, `arXiv:2207.03199v1`) compare 11 binomial proportion interval estimators without display rounding using the expected interval score (lower is better) under a uniform prior on $p \in [0, 1]$, recommending the Wilson score interval and the uniform-prior equal-tailed (ET) Bayesian credible interval.

Here we examine what happens when reported 95% interval **endpoints** are rounded to $d \in \{2, 3, 4\}$ decimal places across 57 sample sizes ($n = 5, \dots, 60$ and $n = 100$), using a three-way comparison (`et` / `wilson` / `tie`, tolerance `1e-12`, with exact endpoint-identity detection for nearest-even rounding):

1. **Unrounded endpoints (floating-point precision, no display rounding):** The uniform-prior ET interval wins on **57 / 57** sample sizes, as theoretically expected because the equal-tailed Bayesian interval minimizes expected interval score under the uniform prior.
2. **Rounding to 2 decimal places (`d = 2`) causes rank reversals to Wilson:**
   - Outward rounding (floor lower, ceil upper): Wilson overtakes ET on **18 / 57 (31.6%)** sample sizes (`n = 8, 13, 14, 16, 17, 24, 25, 26, 31, 33, 34, 37, 41, 43, 45, 46, 48, 51`), **0 / 57** ties, **39 / 57** ET wins.
   - Nearest-even rounding (Python `round()`, banker's rounding): Wilson overtakes ET on **6 / 57 (10.5%)** sample sizes (`n = 31, 44, 45, 46, 47, 54`), **2 / 57** exact endpoint ties (`n = 11, 60`), **49 / 57** ET wins.
   - At `d = 3` and `d = 4`: **0 / 57** reversals and **0 / 57** ties for both outward and nearest-even rounding.
3. **Observed coverage association (not a standalone causal claim):**
   - In all **18 / 18** `d = 2` outward-rounding reversals, Wilson has strictly lower post-rounding mean coverage than ET. However, in **10 / 39** non-reversals Wilson also has lower coverage than ET, and in the **6 / 57** `d = 2` nearest-even reversals Wilson has **higher or equal** coverage than ET (`0 / 6` with lower coverage). Because the interval score combines both width and miscoverage penalty, post-rounding coverage alone does not uniquely determine the reversal.
4. **Grid-optimal endpoints (`opt_grid`):** Choosing the displayable grid endpoints minimizing posterior expected interval score outperforms the best outward-rounded estimator on **57 / 57** sample sizes at all precisions (`d = 2` mean saving `0.000827`, max `0.001418`; `d = 3` mean `1.99e-5`; `d = 4` mean `1.85e-7`). Compared to simply rounding ET with nearest-even rounding (`d = 2`), the additional gain of `opt_grid` is much smaller (mean `4.67e-6`, beating ET nearest on 17 / 57 sample sizes and tying on 40 / 57).

## Example: `n = 25`, 95% Interval, Uniform Prior

| Reporting rule | Wilson score | Wilson coverage | ET score | ET coverage | Winner |
|---|---:|---:|---:|---:|---|
| Unrounded (`exact`) | 0.34828549 | 0.95265 | 0.34812971 | 0.95000 | ET |
| 2 dp outward (`outward`) | 0.34929739 | 0.95950 | 0.34958701 | 0.96132 | **Wilson** |
| 2 dp nearest-even (`nearest`) | 0.34861422 | 0.95363 | 0.34851525 | 0.95267 | ET |
| 2 dp grid-optimal (`opt_grid`) | — | — | **0.34851525** | 0.95267 | opt_grid (tie w/ ET nearest) |

*(At `n = 25, d = 2`, `opt_grid` ties ET nearest-even to all displayed digits: both yield score `0.34851525` and coverage `0.95267`.)*

## Verification and Reproduction

The script `code/analyze_binom_ci.py` uses **only the Python standard library** (no external packages or network access) and writes `results/summary.json` with LF (`\n`) line endings (generated with Python `3.13.0`; running with a different Python version changes the `python_version` field in `results/summary.json`, and differences in OS or math library may also change trailing floating-point digits, so `MANIFEST.sha256` will not match in those environments):

```bash
python3 code/analyze_binom_ci.py
```

Two integration paths are compared:
- Closed-form analytic expectation using integer-parameter regularized incomplete beta CDFs (binomial tail sums).
- Composite Simpson's rule numerical quadrature split over $[0, l]$, $[l, u]$, and $[u, 1]$.

Both integration paths share the same endpoint calculation; thus they independently cross-check the expectation integration given those endpoints, not the endpoint computation itself.

Verification scope: representative sample sizes ($n = 5, 10, 15, 20, 25, 30, 40, 50, 60, 100$) for unrounded intervals, plus `n = 25, d = 2` for outward, nearest-even, and `opt_grid`. Maximum aggregate discrepancy is `4.853657e-6` overall (within `4.86e-6`; `1.87e-7` at `n = 25, d = 2`, specifically `1.868223e-7` for Wilson nearest-even). Because `4.853657e-6` exceeds both the `d = 4` mean saving (`1.85e-7`) and the `d = 2` `opt_grid` mean improvement over ET nearest-even (`4.67e-6`), the Simpson cross-check confirms agreement to within `1.87e-7` on the checked `n = 25, d = 2` cases and within `4.86e-6` on the representative unrounded cases. Among the 18 `d = 2` outward-rounding reversals, only `n = 25` is directly cross-checked by numerical quadrature; the 6 `d = 2` nearest-even reversals (`n = 31, 44, 45, 46, 47, 54`), `d = 3, 4`, and other unexamined `n` values are not directly cross-checked by Simpson quadrature.

## Limitations

- Restricted to nominal 95% confidence level, uniform prior weight on $p \in [0, 1]$, and $n \in \{5, \dots, 60\} \cup \{100\}$.
- Ranking comparisons cover **only two interval methods**: Wilson score and uniform-prior equal-tailed (ET) Bayes.
- Boundary-weighted priors (e.g., Jeffreys) and coverage-constrained optimal rounding grids are not evaluated here.
- Nearest rounding uses Python `round()` (round-half-to-even).
- Differences in Python version, OS, or math library can alter `python_version` or trailing floating-point digits in `results/summary.json`.

## Related Work

The general observation that rounding confidence interval endpoints outward preserves or increases coverage relative to conventional rounding is already known:

- Weiss, P. S. (2023). *How Rounding a Confidence Interval Impacts Its Coverage Rate: A Simulation Study* (`SSRN 4565479`, `doi:10.2139/ssrn.4565479`, preprint). Studies classical $t$-intervals for the population mean (Normal, Discrete Uniform, and Exponential populations; $n \in \{10, 50, 100\}$) using empirical coverage rate only, and explicitly notes that rounding effects may differ for proportions.
- Patil, V. V., & Kulkarni, H. V. (2012). *Comparison of Confidence Intervals for the Poisson Mean: Some New Aspects*. *REVSTAT – Statistical Journal*, 10(2), 211–227 (abstract/summary consulted; full text not read). Notes that outward endpoint rounding for Poisson mean intervals substantially improves coverage with a small increase in expected length; evaluated by coverage, length, and non-coverage balance rather than the interval score.

In contrast, the present note focuses on **binomial proportions**, evaluates intervals with the **expected interval score** (combining width and miscoverage penalty), documents **ranking reversals between Wilson and uniform-prior ET Bayes** under 2-decimal rounding, and evaluates **posterior-expected-score optimization of displayable endpoints**.

- Hofer, L. J., & Held, L. (2022). *Comparing Confidence Intervals for a Binomial Proportion with the Interval Score* (`arXiv:2207.03199v1`).
- Reference R code: `https://github.com/lisajohanna/intervalscoreCode` (commit `c7170bff9ffbbe25243ce4601bce15de3e7e4437`).

## AI Assistance Disclosure

AI coding and research assistants (Antigravity Gemini Helium, OpenAI Codex, and Anthropic Claude) were used for literature search, problem formulation checks, code drafting, and independent pre-publication auditing. All numerical results are deterministically reproducible from `code/analyze_binom_ci.py` using only the Python standard library.
