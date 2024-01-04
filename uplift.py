from sklift.metrics import qini_auc_score

from emailuplift.curves import area_above_random
from emailuplift.data import comparison, features, load
from emailuplift.models import ClassTransform, Response, SLearner, TLearner
from emailuplift.splits import check_disjoint, make_splits

# split once on all 64k customers (stratified by arm) so mens / womens / any
# comparisons share the same customers per split. before, each comparison was
# split separately and a no-email customer could be train in one and test in another
full = load()
splits = make_splits(full)
print(check_disjoint(splits))
df = comparison(full).merge(splits, on="customer_id")
train, valid, test = (df[df.split == s] for s in ["train", "valid", "test"])
Xtr, Xva = features(train), features(valid)

for m in [Response(), SLearner(), TLearner(), ClassTransform()]:
    m.fit(Xtr, train.treatment, train.visit)
    s = m.score(Xva)
    print(f"{m.name:16s} qini auc (sklift) {qini_auc_score(valid.visit, s, valid.treatment):.4f}"
          f"  area above random {area_above_random(valid.visit, s, valid.treatment):.2f}")

# policies at a 30% budget. the uplift model is picked on validation (qini area)
# and every cut-off is the 70th percentile of VALIDATION scores, then applied to
# test unchanged. test is only looked at here
import numpy as np  # noqa: E402

from emailuplift.effects import policy_value  # noqa: E402

BUDGET = 0.3
Xte = features(test)
yt, tt = test.visit.values, test.treatment.values
fitted = {}
for m in [Response(), SLearner(), TLearner(), ClassTransform()]:
    fitted[m.name] = m.fit(Xtr, train.treatment, train.visit)
qa = {n: area_above_random(valid.visit, m.score(Xva), valid.treatment) for n, m in fitted.items() if n != "response"}
best = max(qa, key=qa.get)
print("selected on valid:", best)

print("random 30%", round(1000 * BUDGET * policy_value(yt, tt, np.ones(len(yt), bool), 0.5), 2))
for name in ["response", best]:
    thr = np.quantile(fitted[name].score(Xva), 1 - BUDGET)
    target = fitted[name].score(Xte) > thr
    print(name, f"share {target.mean():.3f}", round(1000 * policy_value(yt, tt, target, 0.5), 2),
          "incremental visits per 1000 customers")
