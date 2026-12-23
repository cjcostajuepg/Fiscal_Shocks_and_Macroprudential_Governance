"""Bloco D: variancia, persistencia e caudas do hiato de credito segundo omega (Proposicoes 3-5).

D1 (entre paises): para cada pais e janela da medida de omega, com o hiato trimestral z:
    dp(z), persistencia AR(1) trimestral, curtose em excesso e indice de Hill de |z| padronizado.
    Regressao entre paises em omega medio, com e sem controles (avancado, credito/PIB medio,
    media e dp do impulso fiscal) e com a interacao omega x dp(g) sugerida pela Proposicao 4.
    Inferencia por permutacao de omega entre paises.
    Hill agrupado: paises acima vs abaixo da mediana de omega, |z| padronizado por pais.
D2 (intrapais): |z| em t+h (anual) em omega_{t-1}, g e omega x g, EF pais e ano.
"""
import numpy as np, pandas as pd, warnings
import statsmodels.api as sm
warnings.filterwarnings("ignore")
from linearmodels.panel import PanelOLS

rng = np.random.default_rng(2026)
q = pd.read_csv("painel_trimestral.csv", parse_dates=["date"])
q["year"] = q.date.dt.year
a = pd.read_csv("painel_anual_mp.csv")
rsi = pd.read_csv("painel_anual_rsi.csv")[["iso3", "year", "omega_rsi", "omega_rsi_L1"]]
a = a.drop(columns=["omega_rsi_L1"], errors="ignore").merge(rsi, on=["iso3", "year"], how="left")
iso = a.groupby("iso2")[["iso3", "AE"]].first().reset_index()

MED = {"omega_cbie": ("omega", 1991, 2023), "omega_rsi": ("omega_rsi", 2000, 2019), "omega_mp": ("omega_mp", 2006, 2023)}


def hill(x, frac=0.10):
    x = np.sort(np.abs(x[np.isfinite(x)]))[::-1]
    k = max(int(frac * len(x)), 5)
    if len(x) <= k + 1:
        return np.nan
    return 1.0 / np.mean(np.log(x[:k] / x[k]))


def stats_pais(lab):
    col, y0, y1 = MED[lab]
    rows = []
    for c, d in q[(q.year >= y0) & (q.year <= y1)].groupby("iso2"):
        z = d.sort_values("date").z.dropna().values
        if len(z) < 40:
            continue
        ar = sm.OLS(z[1:], sm.add_constant(z[:-1])).fit().params[1]
        an = a[(a.iso2 == c) & (a.year >= y0) & (a.year <= y1)]
        rows.append(dict(iso2=c, n=len(z), sd=np.std(z), lsd=np.log(np.std(z)), ar=ar,
                         kurt=pd.Series(z).kurt(), hill=hill((z - z.mean()) / z.std()),
                         w=an[col].mean(), g_mu=an.g.mean(), g_sd=an.g.std(),
                         cred=np.log(an.credito_privado.mean()) if an.credito_privado.notna().any() else np.nan))
    s = pd.DataFrame(rows).merge(iso, on="iso2")
    return s.dropna(subset=["w", "g_sd", "cred"])


def reg(s, y, xs):
    X = sm.add_constant(s[xs]); return sm.OLS(s[y], X).fit(cov_type="HC1")


def perm_p(s, y, xs, coef, n=2000):
    b0 = reg(s, y, xs).params[coef]
    d = []
    for _ in range(n):
        s2 = s.copy(); idx = rng.permutation(len(s2))
        for v in ["w", "w_gsd"]:
            if v in s2:
                pass
        s2["w"] = s["w"].values[idx]
        if "w_gsd" in xs:
            s2["w_gsd"] = (s2.w - s2.w.mean()) * (s2.g_sd - s2.g_sd.mean())
        d.append(reg(s2, y, xs).params[coef])
    d = np.array(d)
    return b0, np.mean(np.sign(b0) * d >= abs(b0)), np.mean(np.abs(d) >= abs(b0))


out = []
hill_rows = []
def _main():
  pass
for lab in (MED if __name__ == "__main__" else []):
    s = stats_pais(lab)
    s["w_gsd"] = (s.w - s.w.mean()) * (s.g_sd - s.g_sd.mean())
    ctrl = ["AE", "cred", "g_mu", "g_sd"]
    for y, sinal in [("lsd", "+"), ("ar", "+"), ("kurt", "+"), ("hill", "-")]:
        for spec, xs, coef in [("so omega", ["w"], "w"), ("com controles", ["w"] + ctrl, "w"),
                               ("interacao w x dp(g)", ["w"] + ctrl + ["w_gsd"], "w_gsd")]:
            ss = s.dropna(subset=[y] + ctrl).reset_index(drop=True)
            ss["w_gsd"] = (ss.w - ss.w.mean()) * (ss.g_sd - ss.g_sd.mean())
            r = reg(ss, y, xs)
            b, p1, p2 = perm_p(ss, y, xs, coef, n=1000)
            out.append([lab, y, sinal, spec, len(ss), round(b, 3), round(b / r.bse[coef], 2), round(p1, 3), round(p2, 3)])
    # Hill agrupado: acima vs abaixo da mediana de omega
    med = s.w.median()
    zs = {}
    for c, d in q[(q.year >= MED[lab][1]) & (q.year <= MED[lab][2])].groupby("iso2"):
        z = d.z.dropna().values
        if c in set(s.iso2) and len(z) > 1:
            zs[c] = (z - z.mean()) / z.std()
    alto = [c for c in s.iso2 if s.set_index("iso2").w[c] > med]
    baixo = [c for c in s.iso2 if c not in alto]
    h_alto = hill(np.concatenate([zs[c] for c in alto])); h_baixo = hill(np.concatenate([zs[c] for c in baixo]))
    dif0 = h_alto - h_baixo; dd = []
    paises = list(s.iso2)
    for _ in range(1000):
        pr = rng.permutation(paises); A = pr[:len(alto)]; B = pr[len(alto):]
        dd.append(hill(np.concatenate([zs[c] for c in A])) - hill(np.concatenate([zs[c] for c in B])))
    dd = np.array(dd)
    hill_rows.append([lab, len(alto), len(baixo), round(h_alto, 2), round(h_baixo, 2), round(dif0, 2),
                      round(np.mean(dd <= dif0), 3)])

if __name__ == "__main__":
    T = pd.DataFrame(out, columns=["omega", "estatistica", "sinal previsto", "especificacao", "N", "coef", "t (HC1)", "p perm. uni", "p perm. bi"])
    pd.set_option("display.width", 200)
    print("=== D1: entre paises ===")
    print(T.to_string(index=False)); T.to_csv("bloco_d_entre_paises.csv", index=False)
    H = pd.DataFrame(hill_rows, columns=["omega", "paises omega alto", "paises omega baixo", "Hill alto", "Hill baixo", "diferenca", "p perm. (alto < baixo)"])
    print("\n=== D1: indice de Hill agrupado (|z| padronizado, 10% superiores) ===")
    print(H.to_string(index=False)); H.to_csv("bloco_d_hill.csv", index=False)
    
    # ---------- D2: intrapais ----------
    a = a.sort_values(["iso2", "year"])
    a["absz"] = a.z.abs()
    a["omega_cbie_L1"] = a.omega_L1
    res = []
    for lab, w, y0, y1 in [("omega_cbie", "omega_cbie_L1", 1991, 2023), ("omega_rsi", "omega_rsi_L1", 2000, 2020), ("omega_mp", "omega_mp_L1", 2006, 2023)]:
        for h in (0, 2, 4):
            d = a.copy()
            d["y"] = d.groupby("iso2").absz.shift(-h)
            d["w"] = d[w]; d["gw"] = d.g * d[w]
            d["absz_L1"] = d.groupby("iso2").absz.shift(1)
            d["g_L1"] = d.groupby("iso2").g.shift(1)
            dd = d[(d.year >= y0) & (d.year <= y1)][["iso2", "year", "y", "w", "g", "gw", "absz_L1", "g_L1", "growth", "infl"]].dropna().set_index(["iso2", "year"])
            r = PanelOLS(dd.y, dd.drop(columns="y"), entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
            res.append([lab, h, f"{r.params['w']:.2f} ({r.tstats['w']:.1f})", f"{r.params['gw']:.2f} ({r.tstats['gw']:.1f})", int(r.nobs)])
    R = pd.DataFrame(res, columns=["omega", "h", "omega_{t-1}", "g x omega", "N"])
    print("\n=== D2: |z| em t+h, EF pais e ano ===")
    print(R.to_string(index=False)); R.to_csv("bloco_d_intrapais.csv", index=False)
    