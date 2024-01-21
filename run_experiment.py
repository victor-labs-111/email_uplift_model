"""Email uplift on the Hillstrom experiment.

    python run_experiment.py                 # primary: womens e-mail vs no e-mail
    python run_experiment.py --comparison mens
    python run_experiment.py --comparison any

Protocol (fixed before looking at any outcome model results):
  * outcome = visit within two weeks (binary)
  * primary comparison: Womens E-Mail vs No E-Mail, design propensity 1/2
    (mens and "any e-mail", p = 2/3, are secondary)
  * customers split 60/20/20 once (results/splits.csv)
  * models fit on train; the uplift model used for the policy is the one with
    the largest Qini area on VALIDATION; the response policy is prespecified
    (response_gbm)
  * budget: e-mail 30% of customers. Each policy's score threshold is the 70th
    percentile of its validation scores and is applied unchanged to test
  * test set is only used for the final numbers below
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklift.metrics import qini_auc_score  # noqa: E402

from emailuplift.curves import area_above_random, qini_curve  # noqa: E402
from emailuplift.data import comparison, features, load  # noqa: E402
from emailuplift.effects import ate, balance, bootstrap_policies, ipw_terms, policy_value  # noqa: E402
from emailuplift.models import all_models  # noqa: E402
from emailuplift.splits import check_disjoint, make_splits  # noqa: E402

BUDGET = 0.30
RESPONSE_POLICY = "response_gbm"
N_BOOT = 2000
SUBGROUPS = ["womens", "mens", "newbie", "channel", "zip_code"]
OUT = Path("results")


def ci(draws):
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def subgroup_effects(sub):
    rows = []
    for col in SUBGROUPS:
        for val, g in sub.groupby(col):
            a = ate(g["visit"], g["treatment"])
            rows.append({"subgroup": col, "value": val, "n": len(g), **{k: a[k] for k in
                         ["treated_rate", "control_rate", "ate", "ci_low", "ci_high"]}})
    return pd.DataFrame(rows)


def main(which):
    OUT.mkdir(exist_ok=True)
    df = load()
    splits_path = OUT / "splits.csv"
    if splits_path.exists():
        splits = pd.read_csv(splits_path)
    else:
        splits = make_splits(df)
        splits.to_csv(splits_path, index=False)
    sizes = check_disjoint(splits)

    sub, p = comparison(df, which)
    sub = sub.merge(splits, on="customer_id", how="left", validate="one_to_one")
    X = features(sub)
    y, t = sub["visit"].values, sub["treatment"].values
    part = {s: (sub["split"] == s).values for s in ["train", "valid", "test"]}

    # balance + average effects
    bal = balance(X, t).assign(split="all")
    for s, m in part.items():
        bal = pd.concat([bal, balance(X[m].reset_index(drop=True), t[m]).assign(split=s)])
    bal.to_csv(OUT / f"balance_{which}.csv", index=False, float_format="%.4f")
    effects = {s: ate(y[m], t[m]) for s, m in [("all", np.ones(len(y), bool))] + list(part.items())}
    subgroup_effects(sub).to_csv(OUT / f"subgroups_{which}.csv", index=False, float_format="%.4f")

    # models
    tr, va, te = part["train"], part["valid"], part["test"]
    rows, scores = [], {}
    for m in all_models(p):
        m.fit(X[tr], t[tr], y[tr])
        s_va, s_te = m.score(X[va]), m.score(X[te])
        scores[m.name] = (s_va, s_te)
        rows.append({"model": m.name,
                     "qini_area_valid": area_above_random(y[va], s_va, t[va]),
                     "qini_area_test": area_above_random(y[te], s_te, t[te]),
                     "sklift_qini_auc_test": qini_auc_score(y[te], s_te, t[te])})
    qini = pd.DataFrame(rows)
    qini.to_csv(OUT / f"qini_{which}.csv", index=False, float_format="%.5f")
    uplift_models = qini[~qini["model"].str.startswith("response")]
    best = uplift_models.sort_values("qini_area_valid", ascending=False).iloc[0]["model"]

    # policies on test, thresholds frozen on validation
    yt, tt = y[te], t[te]
    targets, info = {}, {}
    for name in [RESPONSE_POLICY, best] + [n for n in uplift_models["model"] if n != best]:
        s_va, s_te = scores[name]
        thr = np.quantile(s_va, 1 - BUDGET)
        targets[name] = s_te > thr
        info[name] = {"threshold_from_valid": float(thr), "share_targeted_test": float(targets[name].mean())}
    targets["email_everyone"] = np.ones(len(yt), bool)
    targets["email_nobody"] = np.zeros(len(yt), bool)

    # who each policy e-mails on test, so the policy values can be re-checked independently
    tgt = pd.DataFrame({"customer_id": sub.loc[te, "customer_id"].values})
    for k, v in targets.items():
        if k not in ("email_everyone", "email_nobody"):
            tgt[k] = v.astype(int)
    tgt.to_csv(OUT / f"targets_{which}.csv", index=False)

    draws = bootstrap_policies(yt, tt, targets, p, n_boot=N_BOOT)
    # random 30%: expected value = BUDGET * value of e-mailing everyone (exact in expectation)
    draws["random_30pct"] = BUDGET * draws["email_everyone"]
    point = {k: policy_value(yt, tt, v, p) for k, v in targets.items()}
    point["random_30pct"] = BUDGET * point["email_everyone"]

    rows = []
    for k in ["random_30pct", RESPONSE_POLICY, best, "email_everyone"] + \
             [n for n in uplift_models["model"] if n != best]:
        lo, hi = ci(draws[k])
        share = BUDGET if k == "random_30pct" else (1.0 if k == "email_everyone" else info[k]["share_targeted_test"])
        rows.append({"policy": k, "role": "selected_uplift" if k == best else "", "share_targeted": share,
                     "incr_visits_per_1000_customers": 1000 * point[k], "ci_low": 1000 * lo, "ci_high": 1000 * hi,
                     "incr_visits_per_1000_emails": 1000 * point[k] / share})
    policies = pd.DataFrame(rows)
    policies.to_csv(OUT / f"policy_{which}.csv", index=False, float_format="%.3f")

    diffs = []
    for a, b in [(best, "random_30pct"), (best, RESPONSE_POLICY), (RESPONSE_POLICY, "random_30pct")]:
        d = draws[a] - draws[b]
        lo, hi = ci(d)
        diffs.append({"policy": a, "vs": b, "diff_per_1000_customers": 1000 * (point[a] - point[b]),
                      "ci_low": 1000 * lo, "ci_high": 1000 * hi, "share_boot_positive": float((d > 0).mean())})
    pd.DataFrame(diffs).to_csv(OUT / f"policy_diff_{which}.csv", index=False, float_format="%.3f")

    # plots (test)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in [RESPONSE_POLICY, best, "t_learner_logit", "s_learner_gbm"]:
        if name in scores and name not in [l.get_label() for l in ax[0].get_lines()]:
            x, q = qini_curve(yt, scores[name][1], tt)
            ax[0].plot(x / len(yt), q, label=name)
    x, q = qini_curve(yt, np.zeros(len(yt)), tt)
    ax[0].plot([0, 1], [0, q[-1]], "k--", label="random")
    ax[0].set_xlabel("share of test customers targeted")
    ax[0].set_ylabel("incremental visits (Qini)")
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"Qini, test ({which} vs no e-mail)")
    fracs = np.linspace(0.05, 1, 20)
    for name in [RESPONSE_POLICY, best]:
        s_te = scores[name][1]
        vals = [1000 * policy_value(yt, tt, s_te >= np.quantile(s_te, 1 - f), p) for f in fracs]
        ax[1].plot(fracs, vals, marker=".", label=name)
    ax[1].plot(fracs, 1000 * fracs * point["email_everyone"], "k--", label="random")
    ax[1].axvline(BUDGET, color="grey", lw=0.8)
    ax[1].set_xlabel("budget (share e-mailed, test quantiles)")
    ax[1].set_ylabel("incremental visits per 1000 customers")
    ax[1].legend(fontsize=8)
    ax[1].set_title("value vs budget (test, descriptive)")
    fig.tight_layout()
    fig.savefig(OUT / f"curves_{which}.png", dpi=120)

    summary = {"comparison": which, "design_propensity": p, "budget": BUDGET, "split_sizes_all_customers": sizes,
               "rows_in_comparison": len(sub), "effects": effects, "selected_uplift_model": best,
               "response_policy": RESPONSE_POLICY, "policy_info": info,
               "max_abs_smd": float(bal["smd"].abs().max()), "n_boot": N_BOOT,
               "ipw_check_email_everyone_equals_ate_test": [point["email_everyone"], effects["test"]["ate"]],
               "ipw_terms_mean_test": float(ipw_terms(yt, tt, p).mean())}
    (OUT / f"summary_{which}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["comparison", "selected_uplift_model", "max_abs_smd"]}))
    print(f"ATE test {effects['test']['ate']:.4f} [{effects['test']['ci_low']:.4f}, {effects['test']['ci_high']:.4f}]")
    print(qini.to_string(index=False))
    print(policies.to_string(index=False))
    print(pd.DataFrame(diffs).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comparison", choices=["womens", "mens", "any"], default="womens")
    main(ap.parse_args().comparison)
