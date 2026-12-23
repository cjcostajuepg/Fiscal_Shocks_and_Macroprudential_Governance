"""Blocos A e B com omega_mp (governanca macroprudencial), 2006-2023, mais robustez."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from linearmodels.panel import PanelOLS
from painel_lp import pan, bloco_a, bloco_b, lags, cell
import omega_mp  # gera omega_mp.csv

om = pd.read_csv("omega_mp.csv")[["iso3", "year", "omega_mp", "A_decisor", "B_comite", "conf"]]
p = pan.merge(om, on=["iso3", "year"], how="left").sort_values(["iso2", "year"])
G = p.groupby("iso2")
for v in ["omega_mp", "A_decisor", "B_comite"]:
    p[v + "_L1"] = G[v].shift(1)
p["omega_mp_dm"] = p.omega_mp_L1 - p.groupby("iso2").omega_mp_L1.transform("mean")
rsi = pd.read_csv("painel_anual_rsi.csv")[["iso3", "year", "omega_rsi_L1"]]
p = p.merge(rsi, on=["iso3", "year"], how="left")
p.to_csv("painel_anual_mp.csv", index=False)
S, E = 2006, 2023

rows = []
for w in ["omega_mp_L1", "omega_mp_dm", "A_decisor_L1", "B_comite_L1"]:
    for h in range(4):
        r = bloco_a(p, h, wvar=w, start=S, end=E)
        rows.append(["A", w, h, cell(r, "g"), cell(r, "gw"), int(r.nobs)])
for w in ["omega_mp_L1", "omega_mp_dm"]:
    for h in (1, 2, 3):
        r = bloco_b(p, h, wvar=w, start=S, end=E)
        rows.append(["B", w, h, cell(r, "zg"), cell(r, "zgw"), int(r.nobs)])
T = pd.DataFrame(rows, columns=["bloco", "omega", "h", "g (A) / zg (B)", "gw (A) / zgw (B)", "N"])
print(T.to_string(index=False)); T.to_csv("painel_mp_resultados.csv", index=False)


def corrida(df, h, ws, start=S, end=E):
    d = df.copy()
    y = sum(d.groupby("iso2").m_net.shift(-j) for j in range(h + 1)).rename("y")
    X = pd.DataFrame({"g": d.g}, index=d.index)
    for w in ws:
        X["g_" + w] = d.g * d[w]; X[w] = d[w]
    X = X.join(lags(d, ["m_net", "g", "z", "growth", "infl"]))
    data = pd.concat([y, X, d[["iso2", "year"]]], axis=1)
    data = data[(data.year >= start) & (data.year <= end)].dropna().set_index(["iso2", "year"])
    return PanelOLS(data.y, data.drop(columns="y"), entity_effects=True, time_effects=True,
                    drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)


print("\n=== corrida (Bloco A): omega_mp vs omega_cbie vs omega_rsi ===")
for h in range(4):
    r = corrida(p, h, ["omega_mp_L1", "omega_L1", "omega_rsi_L1"])
    print(h, "mp:", cell(r, "g_omega_mp_L1"), " cbie:", cell(r, "g_omega_L1"), " rsi:", cell(r, "g_omega_rsi_L1"), " N", int(r.nobs))


def perm(fun, coef, w, n=300, seed=5, **kw):
    b0 = fun(p, **kw).params[coef]
    rng = np.random.default_rng(seed); paises = p.iso2.unique()
    traj = {c: p.loc[p.iso2 == c].set_index("year")[w] for c in paises}
    d = []
    for _ in range(n):
        m = dict(zip(paises, rng.permutation(paises))); p2 = p.copy()
        p2[w] = [traj[m[c]].get(y, np.nan) for c, y in zip(p2.iso2, p2.year)]
        d.append(fun(p2, **kw).params[coef])
    d = np.array(d)
    return b0, np.mean(np.sign(b0) * d >= abs(b0)), np.mean(np.abs(d) >= abs(b0))


def loo(fun, coef, **kw):
    out = []
    for c in p.iso2.unique():
        r = fun(p[p.iso2 != c], **kw); out.append((c, r.params[coef], r.params[coef] / r.std_errors[coef]))
    o = pd.DataFrame(out, columns=["fora", "b", "t"]); i = o.t.abs().idxmin()
    return f"[{o.b.min():.3f}, {o.b.max():.3f}], t mais fraco {o.t[i]:.2f} (sem {o.fora[i]})"


print()
casos = [("A h=0 nivel", bloco_a, "gw", "omega_mp_L1", dict(h=0, wvar="omega_mp_L1", start=S, end=E)),
         ("A h=2 nivel", bloco_a, "gw", "omega_mp_L1", dict(h=2, wvar="omega_mp_L1", start=S, end=E)),
         ("A h=2 intrapais", bloco_a, "gw", "omega_mp_dm", dict(h=2, wvar="omega_mp_dm", start=S, end=E)),
         ("B h=2 nivel", bloco_b, "zgw", "omega_mp_L1", dict(h=2, wvar="omega_mp_L1", start=S, end=E)),
         ("B h=2 intrapais", bloco_b, "zgw", "omega_mp_dm", dict(h=2, wvar="omega_mp_dm", start=S, end=E))]
for nome, fun, coef, w, kw in casos:
    b0, p1, p2 = perm(fun, coef, w, **kw)
    print(f"{nome}: {b0:.3f}; permutacao p uni {p1:.3f}, bi {p2:.3f}; LOO {loo(fun, coef, **kw)}")

print("\n=== so paises com codificacao de confianca alta ===")
alta = p[p.conf == "high"]
for nome, fun, coef, kw in [("A h=0 nivel", bloco_a, "gw", dict(h=0, wvar="omega_mp_L1")),
                            ("A h=2 nivel", bloco_a, "gw", dict(h=2, wvar="omega_mp_L1")),
                            ("B h=2 nivel", bloco_b, "zgw", dict(h=2, wvar="omega_mp_L1"))]:
    r = fun(alta, start=S, end=E, **kw); print(nome, cell(r, "g" if coef == "gw" else "zg"), cell(r, coef), int(r.nobs))
print("\n=== Driscoll-Kraay ===")
for nome, fun, coef, w, kw in casos:
    r = fun(p, cov="kernel", **kw); print(nome, cell(r, coef))
print("\n=== sem 2008-2009 e 2020-2021 ===")
q = p[~p.year.isin([2008, 2009, 2020, 2021])]
for nome, fun, coef, w, kw in casos:
    r = fun(q, **kw); print(nome, cell(r, coef), int(r.nobs))
