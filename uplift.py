from sklift.metrics import qini_auc_score

from emailuplift.curves import area_above_random
from emailuplift.data import comparison, features, load
from emailuplift.models import ClassTransform, Response, SLearner, TLearner
from emailuplift.splits import split

df = comparison(load())
train, valid, test = split(df)
Xtr, Xva = features(train), features(valid)

for m in [Response(), SLearner(), TLearner(), ClassTransform()]:
    m.fit(Xtr, train.treatment, train.visit)
    s = m.score(Xva)
    print(f"{m.name:16s} qini auc (sklift) {qini_auc_score(valid.visit, s, valid.treatment):.4f}"
          f"  area above random {area_above_random(valid.visit, s, valid.treatment):.2f}")
