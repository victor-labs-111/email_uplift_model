import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklift.metrics import qini_auc_score

from emailuplift.curves import area_above_random
from emailuplift.data import comparison, features, load
from emailuplift.splits import split

df = comparison(load())
train, valid, test = split(df)
Xtr, Xva = features(train), features(valid)

# response model: who visits when e-mailed
resp = LogisticRegression(max_iter=1000).fit(Xtr[train.treatment == 1], train.visit[train.treatment == 1])
r_va = resp.predict_proba(Xva)[:, 1]
print("response auc (valid, treated)", roc_auc_score(valid.visit[valid.treatment == 1], r_va[valid.treatment == 1]))

# t-learner
m1 = LogisticRegression(max_iter=1000).fit(Xtr[train.treatment == 1], train.visit[train.treatment == 1])
m0 = LogisticRegression(max_iter=1000).fit(Xtr[train.treatment == 0], train.visit[train.treatment == 0])
u_va = m1.predict_proba(Xva)[:, 1] - m0.predict_proba(Xva)[:, 1]

for name, s in [("response", r_va), ("t-learner", u_va)]:
    print(name, "qini auc (sklift)", round(qini_auc_score(valid.visit, s, valid.treatment), 4),
          "area above random", round(area_above_random(valid.visit, s, valid.treatment), 2))
