from emailuplift.data import comparison, load
from emailuplift.effects import ate

df = load()
for arm in ["Womens E-Mail", "Mens E-Mail"]:
    s = comparison(df, arm)
    r = ate(s.visit, s.treatment)
    print(f"{arm}: {r['treated_rate']:.4f} vs {r['control_rate']:.4f}  ate {r['ate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")

from emailuplift.data import features  # noqa: E402
from emailuplift.effects import balance  # noqa: E402

s = comparison(df, "Womens E-Mail")
print(balance(features(s), s.treatment).round(4).to_string(index=False))
