"""Parecer II, exercicio 3: custo marginal da divida = rendimento de 10 anos (FRED/OECD MEI, media anual).
Delta y_{t-1 -> t+h} sobre sG, sG*omega_dm, omega_dm, y_{t-1} + controles; repressao preve coeficiente negativo."""
import numpy as np, pandas as pd
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
rows = []
for ln in open("../data/oecd_yields/fred_irlt10.txt"):
    c, v = ln.strip().split("|")
    for it in v.split():
        y, x = it.split(":"); rows.append(dict(iso2=c, year=2000 + int(y), y10=float(x)))
yl = pd.DataFrame(rows)
p = p.merge(yl, on=["iso2", "year"], how="left").sort_values(["iso2", "year"]).reset_index(drop=True)
p["y10_l1"] = p.groupby("iso2").y10.shift(1)
base = p[(p.year >= 2006) & (p.year <= 2024)].copy(); base["fe_i"] = base.iso2; base["fe_t"] = base.year
out = []
for h in range(3):
    y = lead_change(p, "y10", h).loc[base.index]
    for nome, sub in [("todos", base), ("sem 2020-21", base[~base.year.isin([2020, 2021])]), ("sem GR, PT, IE", base[~base.iso2.isin(["GR", "PT", "IE"])])]:
        d = sub.copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm; d["sx_w"] = d.sx * d.w; d["y10_lag"] = d.y10_l1
        r = ols_wcr(d, y.loc[d.index], ["sx", "sx_w", "w", "y10_lag"] + CTRL_M, "sx_w", -1)
        out.append(dict(h=h, amostra=nome, **r))
out = pd.DataFrame(out); out.to_csv(f"{P}/rendimentos_resultados.csv", index=False)
print(out.round(3).to_string(index=False))
