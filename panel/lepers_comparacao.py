"""Comparacao com Lepers (2025, IMF ER): indice transversal de independencia do formulador macroprudencial (MPI, 2010-18).
1. Cobertura comum e correlacao entre MPI (e categoria institucional) e o nosso omega_mp medio 2010-18.
2. A resposta a surpresas de gasto varia com o MPI (componente entre paises)? Mesmo LP de h=2 com sG*MPI_i, e conjunto com sG*(omega - media)."""
import numpy as np, pandas as pd
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
L = pd.read_excel("../data/lepers/Macropru_index_online.xlsx", "Data")
NM = {"Argentina":"ARG","Australia":"AUS","Austria":"AUT","Belgium":"BEL","Brazil":"BRA","Canada":"CAN","Chile":"CHL","China":"CHN","Colombia":"COL",
"Czech Republic":"CZE","Denmark":"DNK","Finland":"FIN","France":"FRA","Germany":"DEU","Greece":"GRC","Hong Kong":"HKG","Hungary":"HUN","India":"IND",
"Indonesia":"IDN","Ireland":"IRL","Israel":"ISR","Italy":"ITA","Japan":"JPN","Korea":"KOR","Luxembourg":"LUX","Malaysia":"MYS","Mexico":"MEX",
"Netherlands":"NLD","New Zealand":"NZL","Norway":"NOR","Poland":"POL","Portugal":"PRT","Russia":"RUS","Saudi Arabia":"SAU","Singapore":"SGP",
"South Africa":"ZAF","Spain":"ESP","Sweden":"SWE","Switzerland":"CHE","Thailand":"THA","Turkey":"TUR","UK":"GBR","US":"USA"}
L["iso3"] = L.Country.map(NM)
om = pd.read_csv(f"{P}/omega_mp.csv")
w18 = om[om.year.between(2010, 2018)].groupby("iso3")[["omega_mp", "A_decisor", "B_comite"]].mean().reset_index()
m = L.dropna(subset=["iso3"]).merge(w18, on="iso3")
print("paises em comum:", len(m), "de", om.iso3.nunique())
print("fora de Lepers:", sorted(set(om.iso3) - set(m.iso3)))
print(m[["MPI", "PR_indep", "CB_indep", "omega_mp", "A_decisor", "B_comite"]].corr(method="spearman").round(2).loc[["MPI","PR_indep","CB_indep"], ["omega_mp","A_decisor","B_comite"]])
print(m.groupby("CAP").omega_mp.agg(["mean","count"]).round(2))
# variacao no tempo do nosso indice (o que Lepers nao captura)
ch = om.sort_values(["iso3","year"]).groupby("iso3").omega_mp.apply(lambda x: (x.diff().abs() > 0).sum())
print("paises com mudanca de omega 2005-23:", int((ch > 0).sum()), "; em comum com Lepers:", int((ch[ch.index.isin(m.iso3)] > 0).sum()))
m[["iso3","Country","CAP","BB","MPI","omega_mp","A_decisor","B_comite"]].to_csv(f"{P}/lepers_comparacao.csv", index=False)
# 2. regressao
p = p.merge(L[["iso3","MPI"]], on="iso3", how="left")
base = p[(p.year >= 2006) & (p.year <= 2024)].copy(); base["fe_i"] = base.iso2; base["fe_t"] = base.year
y = lead_sum(p, "m_net", 2)
rows = []
d = base.dropna(subset=["MPI"]).copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm
d["sx_M"] = d.sx * (d.MPI - d.MPI.mean()); d["sx_w"] = d.sx * d.w
for nome, cols, t in [("so MPI", ["sx","sx_M"] + CTRL_M, "sx_M"),
                      ("conjunto: MPI", ["sx","sx_M","sx_w","w"] + CTRL_M, "sx_M"),
                      ("conjunto: omega dentro", ["sx","sx_M","sx_w","w"] + CTRL_M, "sx_w"),
                      ("so omega dentro, mesma amostra", ["sx","sx_w","w"] + CTRL_M, "sx_w")]:
    r = ols_wcr(d, y.loc[d.index], cols, t, +1); rows.append(dict(espec=nome, **r))
out = pd.DataFrame(rows); out.to_csv(f"{P}/lepers_regressao.csv", index=False); print(out.round(3).to_string(index=False))
