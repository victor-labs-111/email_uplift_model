from emailuplift.data import comparison, load
from emailuplift.effects import ate

df = load()
for which in ["womens", "mens", "any"]:
    s, p = comparison(df, which)
    r = ate(s.visit, s.treatment)
    print(f"{which} (p={p:.2f}): {r['treated_rate']:.4f} vs {r['control_rate']:.4f}  ate {r['ate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")

from emailuplift.data import features  # noqa: E402
from emailuplift.effects import balance  # noqa: E402

s, _ = comparison(df, "womens")
print(balance(features(s), s.treatment).round(4).to_string(index=False))
