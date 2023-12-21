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
