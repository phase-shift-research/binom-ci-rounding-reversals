import json
import math
import sys
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
Z_95 = 1.959963984540054  # Phi^{-1}(0.975)
TIE_TOL = 1e-12


def beta_cdf_int(p, a, b):
    """Regularized incomplete beta I_p(a, b) for positive integers a, b."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    m = a + b - 1
    lp = math.log(p)
    lq = math.log1p(-p)
    lg_m1 = math.lgamma(m + 1)
    s = 0.0
    if a <= m - a + 1:
        for j in range(0, a):
            s += math.exp(lg_m1 - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * lp + (m - j) * lq)
        return max(0.0, min(1.0, 1.0 - s))
    for j in range(a, m + 1):
        s += math.exp(lg_m1 - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * lp + (m - j) * lq)
    return max(0.0, min(1.0, s))


def beta_ppf_int(q, a, b):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if beta_cdf_int(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_ci(x, n, z=Z_95):
    z2 = z * z
    denom = n + z2
    center = (x + 0.5 * z2) / denom
    half = z * math.sqrt(x * (n - x) / n + 0.25 * z2) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bayes_equal_tailed_ci(x, n, alpha=ALPHA):
    a, b = x + 1, n - x + 1
    return beta_ppf_int(0.5 * alpha, a, b), beta_ppf_int(1.0 - 0.5 * alpha, a, b)


def round_outward(l, u, d):
    scale = 10 ** d
    rl = math.floor(l * scale + 1e-12) / scale
    ru = math.ceil(u * scale - 1e-12) / scale
    return max(0.0, rl), min(1.0, ru)


def round_nearest_even(l, u, d):
    """Python round(): round-half-to-even (banker's rounding), clamped to [0, 1]."""
    scale = 10 ** d
    rl = round(l * scale) / scale
    ru = round(u * scale) / scale
    if rl > ru:
        ru = rl
    return max(0.0, rl), min(1.0, ru)


def compare_scores(w_score, e_score, tol=TIE_TOL):
    """Three-way winner comparing Wilson (w_score) vs uniform-prior ET (e_score).
    Lower interval score is better."""
    diff = w_score - e_score
    if abs(diff) <= tol:
        return "tie"
    return "wilson" if diff < 0.0 else "et"


def expected_is_post_analytic(l, u, x, n, alpha=ALPHA):
    """Closed-form E_{p|x}[IS_alpha(l,u;p)] for p|x ~ Beta(a,b), a=x+1, b=n-x+1."""
    a, b = x + 1, n - x + 1
    mean_p = a / (a + b)
    c_l = beta_cdf_int(l, a, b)
    c_l1 = beta_cdf_int(l, a + 1, b)
    c_u = beta_cdf_int(u, a, b)
    c_u1 = beta_cdf_int(u, a + 1, b)
    pen_low = l * c_l - mean_p * c_l1
    pen_high = mean_p * (1.0 - c_u1) - u * (1.0 - c_u)
    return (u - l) + (2.0 / alpha) * (pen_low + pen_high)


def expected_is_post_simpson(l, u, x, n, alpha=ALPHA, m_seg=120):
    """Independent numerical quadrature via composite Simpson's rule on [0,l], [l,u], [u,1]."""
    a, b = x + 1, n - x + 1
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)

    def pdf(p):
        if p <= 0.0:
            return math.exp(log_norm) if a == 1 else 0.0
        if p >= 1.0:
            return math.exp(log_norm) if b == 1 else 0.0
        return math.exp(log_norm + (a - 1) * math.log(p) + (b - 1) * math.log1p(-p))

    def is_val(p):
        if p < l:
            return (u - l) + (2.0 / alpha) * (l - p)
        if p > u:
            return (u - l) + (2.0 / alpha) * (p - u)
        return (u - l)

    def simp(lo, hi, m):
        if hi <= lo:
            return 0.0
        if m % 2 == 1:
            m += 1
        h = (hi - lo) / m
        s = pdf(lo) * is_val(lo) + pdf(hi) * is_val(hi)
        for i in range(1, m):
            w = 4.0 if i % 2 == 1 else 2.0
            p = lo + i * h
            s += w * pdf(p) * is_val(p)
        return s * h / 3.0

    return simp(0.0, l, m_seg) + simp(l, u, m_seg) + simp(u, 1.0, m_seg)


def opt_grid_ci(x, n, d, alpha=ALPHA):
    """Grid endpoints minimizing posterior expected IS under uniform prior."""
    scale = 10 ** d
    le, ue = bayes_equal_tailed_ci(x, n, alpha)
    kl = int(math.floor(le * scale))
    ku = int(math.floor(ue * scale))
    l_cands = sorted({max(0, min(scale, kl + dk)) / scale for dk in (-1, 0, 1, 2)})
    u_cands = sorted({max(0, min(scale, ku + dk)) / scale for dk in (-1, 0, 1, 2)})
    best = None
    best_pair = (0.0, 1.0)
    for l in l_cands:
        for u in u_cands:
            if l <= u:
                v = expected_is_post_analytic(l, u, x, n, alpha)
                if best is None or v < best:
                    best = v
                    best_pair = (l, u)
    return best_pair


def eval_method(n, intervals, alpha=ALPHA, check_simpson=False):
    tot_is_a = 0.0
    tot_is_b = 0.0
    tot_cov = 0.0
    tot_w = 0.0
    max_diff = 0.0
    for x, (l, u) in enumerate(intervals):
        a, b = x + 1, n - x + 1
        ia = expected_is_post_analytic(l, u, x, n, alpha)
        tot_is_a += ia
        if check_simpson:
            ib = expected_is_post_simpson(l, u, x, n, alpha)
            tot_is_b += ib
            max_diff = max(max_diff, abs(ia - ib))
        tot_cov += beta_cdf_int(u, a, b) - beta_cdf_int(l, a, b)
        tot_w += (u - l)
    k = n + 1
    res = {"score": tot_is_a / k, "coverage": tot_cov / k, "width": tot_w / k}
    if check_simpson:
        res["score_simpson"] = tot_is_b / k
        res["max_post_diff"] = max_diff
        res["agg_diff"] = abs(tot_is_a / k - tot_is_b / k)
    return res


def main():
    ns = list(range(5, 61)) + [100]
    digits_list = [2, 3, 4]
    max_agg_diff = 0.0
    max_post_diff = 0.0

    rows = []
    outcomes = {
        f"d{d}_{mode}": {"wilson": 0, "et": 0, "tie": 0, "wilson_ns": [], "tie_ns": []}
        for d in digits_list
        for mode in ("outward", "nearest")
    }
    exact_winner_counts = {"wilson": 0, "et": 0, "tie": 0}
    opt_savings_vs_outward = {f"d{d}": [] for d in digits_list}
    opt_savings_vs_et_nearest = {f"d{d}": [] for d in digits_list}

    for n in ns:
        w_raw = [wilson_ci(x, n) for x in range(n + 1)]
        e_raw = [bayes_equal_tailed_ci(x, n) for x in range(n + 1)]
        do_simp = n in (5, 10, 15, 20, 25, 30, 40, 50, 60, 100)

        w_ex = eval_method(n, w_raw, check_simpson=do_simp)
        e_ex = eval_method(n, e_raw, check_simpson=do_simp)
        if do_simp:
            max_agg_diff = max(max_agg_diff, w_ex["agg_diff"], e_ex["agg_diff"])
            max_post_diff = max(max_post_diff, w_ex["max_post_diff"], e_ex["max_post_diff"])

        exact_win = compare_scores(w_ex["score"], e_ex["score"])
        exact_winner_counts[exact_win] += 1

        rec = {"n": n, "exact": {"wilson": w_ex, "et": e_ex, "winner": exact_win}, "digits": {}}
        for d in digits_list:
            w_out_iv = [round_outward(l, u, d) for l, u in w_raw]
            e_out_iv = [round_outward(l, u, d) for l, u in e_raw]
            w_nea_iv = [round_nearest_even(l, u, d) for l, u in w_raw]
            e_nea_iv = [round_nearest_even(l, u, d) for l, u in e_raw]
            opt_iv = [opt_grid_ci(x, n, d) for x in range(n + 1)]

            chk = (n == 25 and d == 2)
            w_out = eval_method(n, w_out_iv, check_simpson=chk)
            e_out = eval_method(n, e_out_iv, check_simpson=chk)
            w_nea = eval_method(n, w_nea_iv, check_simpson=chk)
            e_nea = eval_method(n, e_nea_iv, check_simpson=chk)
            opt_ev = eval_method(n, opt_iv, check_simpson=chk)
            if chk:
                max_agg_diff = max(max_agg_diff, w_out["agg_diff"], e_out["agg_diff"], w_nea["agg_diff"], e_nea["agg_diff"], opt_ev["agg_diff"])

            # Detect exact endpoint identity for nearest rounding
            win_out = compare_scores(w_out["score"], e_out["score"])
            win_nea = "tie" if w_nea_iv == e_nea_iv else compare_scores(w_nea["score"], e_nea["score"])

            outcomes[f"d{d}_outward"][win_out] += 1
            if win_out == "wilson":
                outcomes[f"d{d}_outward"]["wilson_ns"].append(n)
            elif win_out == "tie":
                outcomes[f"d{d}_outward"]["tie_ns"].append(n)

            outcomes[f"d{d}_nearest"][win_nea] += 1
            if win_nea == "wilson":
                outcomes[f"d{d}_nearest"]["wilson_ns"].append(n)
            elif win_nea == "tie":
                outcomes[f"d{d}_nearest"]["tie_ns"].append(n)

            best_out = min(w_out["score"], e_out["score"])
            saving_out = best_out - opt_ev["score"]
            saving_nea = e_nea["score"] - opt_ev["score"]
            opt_savings_vs_outward[f"d{d}"].append(saving_out)
            opt_savings_vs_et_nearest[f"d{d}"].append(saving_nea)

            rec["digits"][f"d{d}"] = {
                "outward": {"wilson": w_out, "et": e_out, "winner": win_out},
                "nearest": {"wilson": w_nea, "et": e_nea, "winner": win_nea, "identical_endpoints": (w_nea_iv == e_nea_iv)},
                "opt_grid": opt_ev,
                "best_outward_minus_opt": saving_out,
                "et_nearest_minus_opt": saving_nea,
            }
        rows.append(rec)

    rev_out = [r for r in rows if r["exact"]["winner"] == "et" and r["digits"]["d2"]["outward"]["winner"] == "wilson"]
    nonrev_out = [r for r in rows if r["exact"]["winner"] == "et" and r["digits"]["d2"]["outward"]["winner"] == "et"]
    rev_nea = [r for r in rows if r["exact"]["winner"] == "et" and r["digits"]["d2"]["nearest"]["winner"] == "wilson"]

    out_rev_w_lower_cov = sum(1 for r in rev_out if r["digits"]["d2"]["outward"]["wilson"]["coverage"] < r["digits"]["d2"]["outward"]["et"]["coverage"])
    out_nonrev_w_lower_cov = sum(1 for r in nonrev_out if r["digits"]["d2"]["outward"]["wilson"]["coverage"] < r["digits"]["d2"]["outward"]["et"]["coverage"])
    nea_rev_w_lower_cov = sum(1 for r in rev_nea if r["digits"]["d2"]["nearest"]["wilson"]["coverage"] < r["digits"]["d2"]["nearest"]["et"]["coverage"])

    n25 = [r for r in rows if r["n"] == 25][0]

    summary = {
        "python_version": sys.version.split()[0],
        "n_values_tested": len(ns),
        "n_range": "5..60 + 100",
        "tie_tolerance": TIE_TOL,
        "rounding_rule_nearest": "round-half-to-even (Python round())",
        "exact_winner_counts": exact_winner_counts,
        "verification": {
            "scope": "n in {5,10,15,20,25,30,40,50,60,100} unrounded; n=25, d=2 outward/nearest/opt_grid",
            "max_agg_abs_diff_analytic_vs_simpson": max_agg_diff,
            "max_post_abs_diff_analytic_vs_simpson": max_post_diff,
        },
        "outcomes": outcomes,
        "coverage_comparison_d2": {
            "outward_reversals_total": len(rev_out),
            "outward_reversals_wilson_lower_cov": out_rev_w_lower_cov,
            "outward_nonreversals_total": len(nonrev_out),
            "outward_nonreversals_wilson_lower_cov": out_nonrev_w_lower_cov,
            "nearest_reversals_total": len(rev_nea),
            "nearest_reversals_wilson_lower_cov": nea_rev_w_lower_cov,
        },
        "n25_benchmark": n25,
        "opt_grid_vs_best_outward": {
            k: {
                "mean_saving": sum(v) / len(v),
                "max_saving": max(v),
                "beats_count": sum(1 for x in v if x > TIE_TOL),
            }
            for k, v in opt_savings_vs_outward.items()
        },
        "opt_grid_vs_et_nearest": {
            k: {
                "mean_saving": sum(v) / len(v),
                "max_saving": max(v),
                "beats_count": sum(1 for x in v if x > TIE_TOL),
                "ties_count": sum(1 for x in v if abs(x) <= TIE_TOL),
            }
            for k, v in opt_savings_vs_et_nearest.items()
        },
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
