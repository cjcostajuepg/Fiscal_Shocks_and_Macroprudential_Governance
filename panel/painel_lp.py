"""Painel internacional anual: Blocos A e B com efeitos fixos de pais e ano.

g     = impulso fiscal = -(variacao do saldo estrutural, % do PIB potencial)  [WEO GGSB_NPGDP]
g_pb  = alternativa: -(variacao do saldo primario, % do PIB)                     [WEO GGXONLB_NGDP]
omega = 1 - CBIE (Romelli); entra defasado um ano.
Usa so anos com dado efetivo (ate LATEST_ACTUAL_ANNUAL_DATA de cada serie), sem projecoes.

Bloco A: sum_{j=0..h} m_net_{t+j} = beta g_t + gamma g_t w_{t-1} + delta w_{t-1} + FE + controles + u
Bloco B: z_{t+h} = b z_t + c z_t g_t + d z_t w_{t-1} + e z_t g_t w_{t-1} + niveis + FE + controles + u
Erros agrupados por pais (e Driscoll-Kraay na robustez).
"""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

P = "."

# ---------- WEO ----------
w = pd.read_csv("../data/weo/weo.csv", low_memory=False)
w["iso3"] = w.SERIES_CODE.str.split(".").str[0]; w["code"] = w.SERIES_CODE.str.split(".").str[1]
keep = {"GGSB_NPGDP": "sb", "GGXONLB_NGDP": "pb", "NGDP_RPCH": "growth", "PCPIPCH": "infl",
        "NGAP_NPGDP": "ygap", "GGXWDG_NGDP": "debt", "GGX_NGDP": "gexp"}
w = w[w.code.isin(keep)]
years = [c for c in w.columns if c.isdigit()]
long = w.melt(id_vars=["iso3", "code", "LATEST_ACTUAL_ANNUAL_DATA"], value_vars=years, var_name="year", value_name="v")
long["year"] = long.year.astype(int)
long["last"] = pd.to_numeric(long.LATEST_ACTUAL_ANNUAL_DATA, errors="coerce").fillna(2025)
long = long[long.year <= long["last"]]
long["v"] = pd.to_numeric(long.v, errors="coerce")
weo = long.pivot_table(index=["iso3", "year"], columns="code", values="v").rename(columns=keep).reset_index()

pan = pd.read_csv(f"{P}/painel_anual_parcial.csv").merge(weo, on=["iso3", "year"], how="left")
pan = pan.sort_values(["iso2", "year"])
G = pan.groupby("iso2")
pan["g"] = -G.sb.diff()
pan["g_pb"] = -G.pb.diff()
for v in ["omega", "omega_lend", "omega_board"]:
    pan[v + "_L1"] = G[v].shift(1)
pan.to_csv(f"{P}/painel_anual.csv", index=False)


def lags(df, cols, n=2):
    out = {}
    for c in cols:
        for L in range(1, n + 1):
            out[f"{c}_L{L}"] = df.groupby("iso2")[c].shift(L)
    return pd.DataFrame(out, index=df.index)


def bloco_a(df, h, gvar="g", wvar="omega_L1", start=1991, end=2023, cov="clustered"):
    d = df.copy()
    lead = sum(d.groupby("iso2").m_net.shift(-j) for j in range(h + 1))
    X = pd.DataFrame({"g": d[gvar], "gw": d[gvar] * d[wvar], "w": d[wvar]}, index=d.index)
    X = X.join(lags(d, ["m_net", gvar, "z", "growth", "infl"]))
    data = pd.concat([lead.rename("y"), X, d[["iso2", "year"]]], axis=1)
    data = data[(data.year >= start) & (data.year <= end)].dropna().set_index(["iso2", "year"])
    kw = dict(cov_type="clustered", cluster_entity=True) if cov == "clustered" else dict(cov_type="kernel")
    return PanelOLS(data.y, data.drop(columns="y"), entity_effects=True, time_effects=True, drop_absorbed=True).fit(**kw)


def bloco_b(df, h, gvar="g", wvar="omega_L1", zvar="z", start=1991, end=2023, cov="clustered"):
    d = df.copy()
    z, g, wv = d[zvar], d[gvar], d[wvar]
    X = pd.DataFrame({"z": z, "zg": z * g, "zw": z * wv, "zgw": z * g * wv, "g": g, "w": wv, "gw": g * wv}, index=d.index)
    X = X.join(lags(d, [zvar, gvar, "growth", "infl"]))
    y = d.groupby("iso2")[zvar].shift(-h).rename("y")
    data = pd.concat([y, X, d[["iso2", "year"]]], axis=1)
    data = data[(data.year >= start) & (data.year <= end)].dropna().set_index(["iso2", "year"])
    kw = dict(cov_type="clustered", cluster_entity=True) if cov == "clustered" else dict(cov_type="kernel")
    return PanelOLS(data.y, data.drop(columns="y"), entity_effects=True, time_effects=True, drop_absorbed=True).fit(**kw)


def cell(r, k):
    p, s = r.params[k], r.std_errors[k]; t = p / s
    star = "***" if abs(t) > 2.576 else "**" if abs(t) > 1.96 else "*" if abs(t) > 1.645 else ""
    return f"{p:.3f}{star} ({t:.1f})"


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    s = pan[(pan.year >= 1991) & (pan.year <= 2023)]
    print("cobertura g (saldo estrutural):", s.g.notna().sum(), " g_pb:", s.g_pb.notna().sum(),
          " paises com g:", s[s.g.notna()].iso2.nunique())
    print(s[["g", "g_pb", "omega_L1", "z", "m_net"]].describe().round(2).T[["count", "mean", "std", "min", "max"]])
    rows = []
    for gv in ["g", "g_pb"]:
        for h in (0, 1, 2, 3):
            r = bloco_a(pan, h, gv)
            rows.append(["A", gv, h, cell(r, "g"), cell(r, "gw"), cell(r, "w"), int(r.nobs)])
    print("\n=== Bloco A: soma de m_net de t a t+h ===")
    print(pd.DataFrame(rows, columns=["bloco", "g", "h", "beta (g)", "gamma (g x w)", "delta (w)", "N"]).to_string(index=False))
    rows = []
    for gv in ["g", "g_pb"]:
        for h in (1, 2, 3):
            r = bloco_b(pan, h, gv)
            rows.append([gv, h, cell(r, "z"), cell(r, "zg"), cell(r, "zw"), cell(r, "zgw"), int(r.nobs)])
    print("\n=== Bloco B: z_{t+h} ===")
    print(pd.DataFrame(rows, columns=["g", "h", "b (z)", "c (zg)", "d (zw)", "e (zgw)", "N"]).to_string(index=False))
