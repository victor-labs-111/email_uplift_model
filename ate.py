from emailuplift.data import comparison, load

df = load()
for arm in ["Womens E-Mail", "Mens E-Mail"]:
    s = comparison(df, arm)
    t = s[s.treatment == 1].visit.mean()
    c = s[s.treatment == 0].visit.mean()
    print(f"{arm}: visit {t:.4f} vs {c:.4f}  diff {t - c:.4f}")
