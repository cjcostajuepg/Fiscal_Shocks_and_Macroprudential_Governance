"""omega prudencial: 1 - RSI (Fraccaroli, Sowerbutts e Whitworth, 2025), anual 1999-2019.
Roda Blocos A e B com omega_rsi (nivel e desvio da media do pais) e uma corrida de cavalos
contra omega_cbie (independencia monetaria).
Uso: python3 painel_rsi.py /caminho/RSI_index.xlsx
"""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from linearmodels.panel import PanelOLS
from painel_lp import pan, bloco_a, bloco_b, lags, cell

f = sys.argv[1] if len(sys.argv) > 1 else "../data/rsi/RSI_index.tsv"
if f.endswith(".xlsx"):
    xl = pd.ExcelFile(f)
    r = xl.parse(next((s for s in xl.sheet_names if s.lower().startswith("data")), xl.sheet_names[-1]))
else:
    r = pd.read_csv(f, sep="\t")
r.columns = [str(c).strip() for c in r.columns]
r = r.loc[:, ~r.columns.str.startswith("Unnamed")].dropna(subset=["iso"])
# O RSI total (0-3) soma componentes orcamentario e regulatorio que so existem, na maioria dos paises,
# a partir de 2011 (salto artificial). Usamos so o componente institucional (0-1), definido em todo o periodo.
# Valores > 1 sao erros de codificacao (GTM, IDN, ISR, ROM) e viram NaN.
r.loc[r.institutional_indep > 1, "institutional_indep"] = np.nan
r["RSI"] = r["institutional_indep"]
iso = next(c for c in r.columns if c.lower() in ("iso", "iso3", "iso_code"))
r = r.rename(columns={iso: "iso3"})
r["year"] = pd.to_numeric(r.year, errors="coerce")
comp = [c for c in ["RSI", "appointment", "dismissal", "term_ind", "institutional_indep", "budget_indp", "reg_indp"] if c in r.columns]
r = r[["iso3", "year"] + comp].dropna(subset=["year"])
r["year"] = r.year.astype(int)
r["iso3"] = r.iso3.replace({"ROM": "ROU"})
for c in comp:
    r[c] = pd.to_numeric(r[c], errors="coerce")
print("RSI:", r.iso3.nunique(), "paises,", r.year.min(), "-", r.year.max())
print("paises do painel sem RSI:", sorted(set(pan.iso3.dropna()) - set(r.iso3)))

p = pan.merge(r, on=["iso3", "year"], how="left").sort_values(["iso2", "year"])
G = p.groupby("iso2")
p["omega_rsi"] = 1 - p["RSI"]
p["omega_rsi_inst"] = 1 - p.get("institutional_indep", np.nan)
for v in ["omega_rsi", "omega_rsi_inst"]:
    p[v + "_L1"] = G[v].shift(1)
    p[v + "_dm"] = p[v + "_L1"] - p.groupby("iso2")[v + "_L1"].transform("mean")
p["omega_dm"] = p.omega_L1 - p.groupby("iso2").omega_L1.transform("mean")
s = p[(p.year >= 2000) & (p.year <= 2020)]
print("obs com omega_rsi_L1:", s.omega_rsi_L1.notna().sum(), " paises:", s[s.omega_rsi_L1.notna()].iso2.nunique())
print("dp omega_rsi:", round(s.omega_rsi_L1.std(), 3), " dp intrapais:", round(s.omega_rsi_dm.std(), 3),
      " correlacao com omega_cbie:", round(s[["omega_rsi_L1", "omega_L1"]].corr().iloc[0, 1], 2))
ch = s.groupby("iso2").omega_rsi.agg(lambda x: (x.diff().abs() > 0.02).sum())
print("paises com mudanca de RSI:", int((ch > 0).sum()), " eventos:", int(ch.sum()))
p.to_csv("painel_anual_rsi.csv", index=False)

START, END = 2000, 2020
rows = []
for w in ["omega_rsi_L1", "omega_rsi_dm", "omega_rsi_inst_L1", "omega_L1"]:
    for h in range(4):
        ra = bloco_a(p, h, wvar=w, start=START, end=END)
        rows.append(["A", w, h, cell(ra, "g"), cell(ra, "gw"), int(ra.nobs)])
for w in ["omega_rsi_L1", "omega_rsi_dm", "omega_L1"]:
    for h in (1, 2, 3):
        rb = bloco_b(p, h, wvar=w, start=START, end=END)
        rows.append(["B", w, h, cell(rb, "zg"), cell(rb, "zgw"), int(rb.nobs)])
T = pd.DataFrame(rows, columns=["bloco", "omega", "h", "g (A) / zg (B)", "gw (A) / zgw (B)", "N"])
print(T.to_string(index=False)); T.to_csv("painel_rsi_resultados.csv", index=False)


def corrida(df, h, start=START, end=END):
    """Bloco A com as duas medidas de omega ao mesmo tempo (mesma amostra)."""
    d = df.copy()
    y = sum(d.groupby("iso2").m_net.shift(-j) for j in range(h + 1)).rename("y")
    X = pd.DataFrame({"g": d.g, "g_wrsi": d.g * d.omega_rsi_L1, "g_wcbi": d.g * d.omega_L1,
                      "wrsi": d.omega_rsi_L1, "wcbi": d.omega_L1}, index=d.index)
    X = X.join(lags(d, ["m_net", "g", "z", "growth", "infl"]))
    data = pd.concat([y, X, d[["iso2", "year"]]], axis=1)
    data = data[(data.year >= start) & (data.year <= end)].dropna().set_index(["iso2", "year"])
    return PanelOLS(data.y, data.drop(columns="y"), entity_effects=True, time_effects=True,
                    drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)


print("\n=== corrida de cavalos (Bloco A): g x omega_rsi vs g x omega_cbie ===")
for h in range(4):
    rc = corrida(p, h)
    print(h, "rsi:", cell(rc, "g_wrsi"), " cbie:", cell(rc, "g_wcbi"), " N", int(rc.nobs))

# permutacao para Bloco A, h=2, omega_rsi_dm
H = 2; w = "omega_rsi_dm"
g0 = bloco_a(p, H, wvar=w, start=START, end=END).params["gw"]
rng = np.random.default_rng(11); paises = p.iso2.unique()
traj = {c: p.loc[p.iso2 == c].set_index("year")[w] for c in paises}
d = []
for _ in range(300):
    perm = dict(zip(paises, rng.permutation(paises))); p2 = p.copy()
    p2[w] = [traj[perm[c]].get(y, np.nan) for c, y in zip(p2.iso2, p2.year)]
    d.append(bloco_a(p2, H, wvar=w, start=START, end=END).params["gw"])
d = np.array(d)
print(f"\npermutacao Bloco A h=2 ({w}): gamma={g0:.3f}; p unicaudal={np.mean(d <= g0):.3f}; bicaudal={np.mean(np.abs(d) >= abs(g0)):.3f}")
