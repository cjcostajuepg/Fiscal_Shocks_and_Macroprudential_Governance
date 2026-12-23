"""Parecer: componentes do indice (A decisor, B comite) e pesos alternativos. h = 2, dentro do pais."""
import pandas as pd, numpy as np
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
om = pd.read_csv(f"{P}/omega_mp.csv")[["iso3", "year", "A_decisor", "B_comite"]]
p = p.drop(columns=[c for c in ["A_decisor","B_comite"] if c in p.columns]).merge(om, on=["iso3", "year"], how="left").sort_values(["iso2", "year"]).reset_index(drop=True)
G = p.groupby("iso2")
for nm, wa in [("A", 1.0), ("B", 0.0), ("75A25B", .75), ("25A75B", .25), ("50A50B", .5)]:
    p[f"o_{nm}"] = wa * p.A_decisor + (1 - wa) * p.B_comite
    p[f"o_{nm}_L1"] = G[f"o_{nm}"].shift(1)
base = p[(p.year >= 2006) & (p.year <= 2024)].copy(); base["fe_i"] = base.iso2; base["fe_t"] = base.year
rows = []
for nm in ["50A50B", "A", "B", "75A25B", "25A75B"]:
    d = base.copy(); d["w"] = d[f"o_{nm}_L1"] - d.groupby("iso2")[f"o_{nm}_L1"].transform("mean")
    d["sx"] = d.s_gasto; d["sx_w"] = d.sx * d.w
    r = ols_wcr(d, lead_sum(p, "m_net", 2).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M, "sx_w", +1)
    rows.append(dict(indice=nm, paises_com_variacao=int(d.dropna(subset=["w","sx"]).groupby("iso2").w.apply(lambda x: (x.abs()>1e-9).any()).sum()), **r))
# A e B juntos
d = base.copy()
for c in ["A", "B"]:
    d[f"w{c}"] = d[f"o_{c}_L1"] - d.groupby("iso2")[f"o_{c}_L1"].transform("mean"); d[f"sx_w{c}"] = d.s_gasto * d[f"w{c}"]
d["sx"] = d.s_gasto
for t in ["sx_wA", "sx_wB"]:
    r = ols_wcr(d, lead_sum(p, "m_net", 2).loc[d.index], ["sx", "sx_wA", "sx_wB", "wA", "wB"] + CTRL_M, t, +1)
    rows.append(dict(indice=f"A e B juntos: {t}", **r))
out = pd.DataFrame(rows); out.to_csv(f"{P}/componentes_omega.csv", index=False); print(out.round(3).to_string(index=False))
