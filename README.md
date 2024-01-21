# email-uplift

Uplift modelling on Kevin Hillstrom's MineThatData e-mail experiment (2008).
The question isn't "who will visit?" but "who visits *because of* the e-mail?",
and whether targeting on that beats random or response-based targeting at a
fixed budget.

## Data

`Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
from the [MineThatData blog post](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(sha256 `0e589332…`, see `data/README.md`). The post has no explicit licence,
so the file isn't in this repo.

* 64,000 customers who bought in the last 12 months, randomised into three
  equal arms: Mens E-Mail (21,307), Womens E-Mail (21,387), No E-Mail (21,306)
* outcome: **visit** in the two weeks after the e-mail (binary). Conversion and
  spend exist but aren't used.
* pre-treatment features: recency, history (log), mens, womens (bought from that
  department last year), zip_code, newbie, channel. `segment`, `visit`,
  `conversion` and `spend` are never features. `history_segment` is a binned copy
  of `history` and left out.
* no customer id in the file, so row number = customer. 6,562 rows are exact
  duplicates of another row (coarse features, many customers at the $29.99
  history floor). They're kept as separate customers.

## Design

Fixed before fitting any model (`run_experiment.py` docstring):

* **Primary comparison: Womens E-Mail vs No E-Mail** (42,693 customers),
  design propensity p = 1/2. Secondary: Mens vs No E-Mail (p = 1/2) and any
  e-mail vs none (64,000 customers, p = 2/3). The primary arm was picked before
  looking at outcomes. Mens turns out to have the bigger average effect.
* **Split by customer**, once, 60/20/20 train/valid/test, stratified by arm
  (`results/splits.csv`). Every customer is in exactly one split
  (`check_disjoint`), the same split for all three comparisons.
* **Budget: e-mail 30%.** Each policy's score cut-off is the 70th percentile of
  its *validation* scores and is applied unchanged to test, so the share
  targeted on test is close to but not exactly 30%.
* **Policies**:
  * random 30%
  * response ranker (P(visit | x, e-mailed), gradient boosting, prespecified)
  * the uplift model with the largest Qini area on validation, chosen among
    S-learner, T-learner and class-transformation with logistic or gradient
    boosting bases
* **Policy value** on test = Horvitz–Thompson estimate of extra visits versus
  e-mailing nobody, **per customer in the whole test population** (not per
  targeted customer), × 1000:
  Δ(S) = (1/N) Σ 1(i∈S) [T Y / p − (1−T) Y / (1−p)].
  Also shown per 1,000 e-mails.
* **Uncertainty**: 2,000 customer-level bootstrap resamples of the test set,
  paired across policies. The ATE uses a normal approximation.

## Results

### Randomisation and average effect

Max |standardised mean difference| over all features and splits: 0.044
(womens), 0.048 (mens), 0.041 (any) (`results/balance_*.csv`). The arms are
balanced, as they should be.

| comparison | visit rate e-mail | visit rate none | ATE (all customers) | 95% CI |
| --- | ---: | ---: | ---: | --- |
| Womens vs none | 15.1% | 10.6% | **+4.5 pp** | [3.9, 5.2] |
| Mens vs none | 18.3% | 10.6% | +7.7 pp | [7.0, 8.3] |
| Any vs none | 16.7% | 10.6% | +6.1 pp | [5.5, 6.6] |

### Policies at a 30% budget (primary: Womens, test set, 8,539 customers)

| policy | share e-mailed | extra visits / 1000 customers | 95% CI | per 1000 e-mails |
| --- | ---: | ---: | --- | ---: |
| random 30% | 0.300 | 12.2 | [7.4, 16.9] | 41 |
| response ranker (gbm) | 0.304 | **22.3** | [12.6, 32.8] | 73 |
| uplift: T-learner logit (selected on valid) | 0.301 | 18.0 | [8.7, 27.6] | 60 |
| e-mail everyone | 1.000 | 40.8 | [24.8, 56.2] | 41 |

Differences (paired bootstrap, `results/policy_diff_womens.csv`):

| | Δ per 1000 customers | 95% CI |
| --- | ---: | --- |
| response − random | +10.0 | [+2.4, +18.1] |
| selected uplift − random | +5.8 | [−1.6, +13.3] |
| selected uplift − response | −4.2 | [−12.6, +4.0] |

![curves](results/curves_womens.png)

**Takeaways**

* **Targeting beats random**, but here the clear winner is the *response*
  ranker. The uplift model's advantage over random isn't significant, and it
  is not better than the response ranker.
* The response ranker works on this data because the e-mail effect is largest
  for customers who are likely to visit anyway (`results/subgroups_womens.csv`):
  the Womens e-mail adds +7.3 pp for previous womens-department buyers vs
  +1.1 pp for the rest, and those buyers also visit a bit more without e-mail
  (11.1% vs 10.0%). When
  high baseline and high lift go together, a response model gets much of the
  ranking right. It is not a general result (see the exercise below).
* **Model selection on validation is noisy.** The selected T-learner had a
  validation Qini area of 43.8 but 24.3 on test. Other uplift models ended
  up better on test (class-transform gbm 25.2). For the Mens comparison every
  uplift model's validation Qini area is about 0 or negative (selection is
  essentially random), and the response ranker beats the selected model with
  CI [−18.5, −0.7]. For "any e-mail", the selected class-transform gbm beats
  random (+8.2 [2.1, 14.5]) but not the response ranker.
* At larger budgets (roughly 40-70%) the uplift curve lies above the response curve
  on test (right panel). That's descriptive only, the budget was fixed at 30%
  beforehand.

Secondary comparisons: `results/policy_mens.csv`, `results/policy_any.csv`
and the matching diff, qini and subgroup files.

### Response model vs uplift model (the exercise)

A response model estimates P(visit | e-mail, x) = P(visit | no e-mail, x) +
uplift(x). Ranking by it puts customers who would visit anyway at the top
whenever baseline varies more than uplift. In this data the two happen to move
together for the womens-buyer subgroup, so the response ranker isn't penalised
much. In a population where loyal customers visit regardless, it would spend
the budget on them.

## Checks

* `tests/test_effects.py`: the spec example (12/100 treated vs 9/100 control →
  3 pp), the policy denominator is all customers, e-mail-everyone equals the
  Horvitz–Thompson estimator, weights for p = 2/3.
* `tests/test_curves.py`: our Qini/uplift curves equal `sklift.metrics` exactly
  (with tied scores).
* With design weights, "e-mail everyone" on test is 40.75 per 1000 against a
  difference in means of 40.24. They differ because the test arms aren't
  exactly 50/50 (4,278 vs 4,261). This is expected for Horvitz–Thompson with
  design weights.

## Running

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the csv in data/ (data/README.md)
python run_experiment.py                      # womens (primary), ~10 s
python run_experiment.py --comparison mens
python run_experiment.py --comparison any
pytest
```

## Caveats

* One experiment, one retailer, one two-week window in 2008. "Visit" is the
  outcome, not revenue.
* Only seven coarse pre-treatment features. Most of the heterogeneity is
  carried by the mens/womens purchase flags.
* Model hyperparameters are fixed defaults, no tuning. The validation-based
  selection between uplift models is itself noisy (see above).
* Bootstrap CIs are conditional on the fitted models (models are not refit per
  resample).
* Uplift estimates are about randomised e-mail assignment in this population.
  They say nothing about other channels, times or customer bases.

## Layout

```
emailuplift/  data.py splits.py effects.py curves.py models.py
run_experiment.py
notebooks/    01_explore.ipynb
results/      splits, balance, subgroups, qini, policy, policy_diff, targets (who each policy e-mails on test), summary json, curves png
tests/
```

## References

* Hillstrom, K. (2008). The MineThatData E-Mail Analytics And Data Mining Challenge.
* Radcliffe, N. J. (2007). Using control groups to target on predicted lift. Direct Marketing Analytics Journal.
* Jaskowski, M. & Jaroszewicz, S. (2012). Uplift modeling for clinical trial data. ICML Workshop.
* Künzel, Sekhon, Bickel & Yu (2019). Metalearners for estimating heterogeneous treatment effects. PNAS.
* Gutierrez, P. & Gérardy, J.-Y. (2017). Causal Inference and Uplift Modelling: A Review of the Literature. PMLR 67.
