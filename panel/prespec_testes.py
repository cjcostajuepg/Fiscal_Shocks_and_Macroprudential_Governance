"""Testes pre-especificados (plano aprovado em 9/dez/2026).
Documento: "Plano de testes pre-especificado -- paper de governanca".

T1 (primario):  z_{t+h} - z_{t-1} = bR s_receita + bG s_gasto + g s_pibnom + controles + EF pais e ano
T5 (primario):  sum_{j=0..h} m_{t+j} = b sG + g sG*w + theta sG*w*sb + ordem inferior + controles + EF
T6 (secundario): z_{t+h} - z_{t-1} = b sG + g sG*w + controles + EF
Estudo de eventos (secundario): reformas |d omega_mp| >= 0.25.
Inferencia: CR1 por pais; valores-p do wild cluster bootstrap restrito (Rademacher, 9999).
Horizonte primario h = 2. Saidas: prespec_resultados.csv, prespec_resultados.txt
"""
import numpy as np, pandas as pd, warnings
from linearmodels.panel import PanelOLS
warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261209)
P = "."
IM = "../data/imapp/iMaPP_database-2025-9-29.xlsx"
B = 9999

# ------------------------------------------------------------------ dados
p = pd.read_csv(f"{P}/painel_anual_mp.csv")
ch = pd.read_csv(f"{P}/choques_fiscais_weo.csv")
p = p.merge(ch[["iso3", "year", "s_gasto", "s_receita", "s_pibnom"]], on=["iso3", "year"], how="left")
for v in ["s_gasto", "s_receita", "s_pibnom"]:
    lo, hi = p[v].quantile([.01, .99]); p[v] = p[v].clip(lo, hi)

# grupos de instrumentos iMaPP (mesma definicao de teoria_lp_instr.py)
GR = {"liquidez": ["Liquidity", "LTD", "RR", "LFX"], "capital": ["CCB", "Conservation", "Capital", "LVR", "LLP", "SIFI"],
      "tomador": ["LTV", "DSTI", "LCG", "LoanR", "LFC", "Tax"]}
keys = ["Country", "ifscode", "iso3", "iso2", "AE", "EMDE", "Year", "Month"]
im = pd.read_excel(IM, sheet_name="MaPP_T").merge(pd.read_excel(IM, sheet_name="MaPP_L"), on=keys)
for g, ins in GR.items():
    im[f"m_{g}"] = (im[[i + "_T" for i in ins]] != 0).sum(axis=1) - (im[[i + "_L" for i in ins]] != 0).sum(axis=1)
ima = im.groupby(["iso2", "Year"])[[f"m_{g}" for g in GR]].sum().reset_index().rename(columns={"Year": "year"})
p = p.merge(ima, on=["iso2", "year"], how="left")

# fatia dos bancos na divida: media t-3..t-1, fracao, centrada
sb = pd.read_csv("../data/arslanalp_tsuda/share_bancos_divida_long.csv")[["iso3", "year", "share_bancos"]]
p = p.merge(sb, on=["iso3", "year"], how="left").sort_values(["iso2", "year"]).reset_index(drop=True)
G = p.groupby("iso2")
p["sb_raw"] = G.share_bancos.transform(lambda x: x.shift(1).rolling(3, min_periods=3).mean()) / 100
p["omega_cbie_L1"] = p.omega_L1
for c in ["z", "z_hh", "m_net", "growth", "infl"]:
    p[f"{c}_l1"] = G[c].shift(1)

CTRL_T1 = ["s_pibnom", "z_l1", "m_net_l1", "growth_l1", "infl_l1"]
CTRL_M = ["s_pibnom", "m_net_l1", "z_l1", "growth_l1", "infl_l1"]


def lead_change(d, var, h):
    return d.groupby("iso2")[var].shift(-h) - d.groupby("iso2")[var].shift(1)


def lead_sum(d, var, h):
    return sum(d.groupby("iso2")[var].shift(-j) for j in range(h + 1))


# ------------------------------------------------------------------ estimador e bootstrap
def fe_design(df, cols):
    X = df[cols].astype(float)
    de = pd.get_dummies(df["fe_i"], prefix="i", drop_first=True, dtype=float)
    dt = pd.get_dummies(df["fe_t"], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([X, de, dt], axis=1); X.insert(0, "const", 1.0)
    X = X.loc[:, X.std() > 0].copy(); X["const"] = 1.0
    return X


def cr1(X, u, cl, k):
    A = np.linalg.pinv(X.values)
    n, kk = X.shape; Gn = cl.nunique()
    s = pd.DataFrame(A[k][:, None] * u[:, None] if u.ndim == 1 else A[k][:, None] * u).groupby(cl.values).sum().values
    return np.sqrt((s**2).sum(0) * Gn / (Gn - 1) * (n - 1) / (n - kk))


def ols_wcr(df, y, cols, target, sign, nboot=B, cl_col="fe_i"):
    """OLS com EF via dummies, t CR1 e p do wild cluster bootstrap restrito (H0: coef = 0)."""
    d = df.assign(_y=y).dropna(subset=["_y"] + cols + ["fe_i", "fe_t"]).reset_index(drop=True)
    X = fe_design(d, cols); yv = d["_y"].values; cl = d[cl_col]
    k = list(X.columns).index(target)
    A = np.linalg.pinv(X.values); beta = A @ yv; u = yv - X.values @ beta
    se = float(cr1(X, u, cl, k)[0])
    t = beta[k] / se
    Xr = X.drop(columns=[target]); br = np.linalg.pinv(Xr.values) @ yv
    fit_r = Xr.values @ br; ur = yv - fit_r
    gid = pd.factorize(cl)[0]; Gn = gid.max() + 1
    V = rng.choice([-1.0, 1.0], size=(Gn, nboot))[gid]          # n x B
    Ys = fit_r[:, None] + ur[:, None] * V
    Bs = A @ Ys; Us = Ys - X.values @ Bs
    sc = pd.DataFrame(A[k][:, None] * Us).groupby(gid).sum().values
    n, kk = X.shape
    ses = np.sqrt((sc**2).sum(0) * Gn / (Gn - 1) * (n - 1) / (n - kk))
    ts = Bs[k] / ses
    p_one = ((ts >= t).mean() if sign > 0 else (ts <= t).mean())
    p_two = (np.abs(ts) >= abs(t)).mean()
    return dict(coef=beta[k], se=se, t=t, p_boot_uni=p_one, p_boot_bi=p_two, N=n, paises=Gn)


def dk(df, y, cols, target):
    d = df.assign(_y=y).dropna(subset=["_y"] + cols).set_index(["iso2", "year"])
    r = PanelOLS(d["_y"], d[cols], entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="kernel")
    return dict(coef=r.params[target], t=r.tstats[target], p_bi=r.pvalues[target])


rows = []
def rec(teste, variante, h, termo, sign, r, papel):
    rows.append(dict(teste=teste, variante=variante, h=h, termo=termo, sinal_previsto="+" if sign > 0 else "-", papel=papel, **r))


base = p[(p.year >= 2006) & (p.year <= 2024)].copy()
base["fe_i"] = base.iso2; base["fe_t"] = base.year

# ------------------------------------------------------------------ T1
def t1_cols(d):
    return ["s_receita", "s_gasto"] + CTRL_T1

for h in range(3):
    y = lead_change(p, "z", h).loc[base.index]
    r = ols_wcr(base, y, t1_cols(base), "s_receita", +1); rec("T1", "principal", h, "beta_R", +1, r, "primario" if h == 2 else "secundario")
    r = ols_wcr(base, y, t1_cols(base), "s_gasto", -1); rec("T1", "principal", h, "beta_G", -1, r, "secundario")
    b2 = base.assign(s_soma=base.s_receita + base.s_gasto)
    r = ols_wcr(b2, y, ["s_receita", "s_soma"] + CTRL_T1, "s_receita", +1); rec("T1", "principal", h, "beta_R - beta_G", +1, r, "secundario")
# robustez T1 em h = 2
y2 = lead_change(p, "z", 2)
for nome, sub in {"sem 2020-21": base[~base.year.isin([2020, 2021])], "avancadas": base[base.AE == 1], "emergentes": base[base.AE == 0]}.items():
    r = ols_wcr(sub, y2.loc[sub.index], t1_cols(sub), "s_receita", +1); rec("T1", nome, 2, "beta_R", +1, r, "robustez")
yhh = lead_change(p, "z_hh", 2).loc[base.index]
r = ols_wcr(base.assign(z_l1=base.z_hh_l1), yhh, t1_cols(base), "s_receita", +1); rec("T1", "hiato familias", 2, "beta_R", +1, r, "robustez")
r = dk(base, y2.loc[base.index], t1_cols(base), "s_receita"); rec("T1", "Driscoll-Kraay", 2, "beta_R", +1, dict(coef=r["coef"], t=r["t"], p_boot_bi=r["p_bi"]), "robustez")


# ------------------------------------------------------------------ T5
def t5_frame(d, s, w):
    d = d.copy()
    d["sx"] = d[s]; d["w"] = d[w]; d["sb"] = d["sb_raw"] - d.loc[d.sb_raw.notna() & d[s].notna(), "sb_raw"].mean()
    d["sx_w"] = d.sx * d.w; d["sx_w_sb"] = d.sx * d.w * d.sb; d["sx_sb"] = d.sx * d.sb; d["w_sb"] = d.w * d.sb
    return d

T5C = ["sx", "sx_w", "sx_w_sb", "w", "sb", "sx_sb", "w_sb"] + CTRL_M
pw = {}
for h in range(3):
    d = t5_frame(base, "s_gasto", "omega_mp_dm")
    r = ols_wcr(d, lead_sum(p, "m_net", h).loc[d.index], T5C, "sx_w_sb", +1); rec("T5", "principal", h, "theta", +1, r, "primario" if h == 2 else "secundario")
    r = ols_wcr(d, lead_sum(p, "m_net", h).loc[d.index], T5C, "sx_w", +1); rec("T5", "principal", h, "gamma (em sb medio)", +1, r, "secundario")
# instrumentos e receita, h = 2
d = t5_frame(base, "s_gasto", "omega_mp_dm")
for g in GR:
    r = ols_wcr(d, lead_sum(p, f"m_{g}", 2).loc[d.index], [c if c != "m_net_l1" else "m_net_l1" for c in T5C], "sx_w_sb", +1)
    rec("T5", f"grupo {g}", 2, "theta", +1, r, "secundario")
dR = t5_frame(base, "s_receita", "omega_mp_dm")
r = ols_wcr(dR, lead_sum(p, "m_net", 2).loc[dR.index], T5C, "sx_w_sb", +1); rec("T5", "choque de receita", 2, "theta", +1, r, "secundario")
# robustez T5 em h = 2
for nome, sub, w in [("sem 2020-21", base[~base.year.isin([2020, 2021])], "omega_mp_dm"), ("avancadas", base[base.AE == 1], "omega_mp_dm"),
                     ("emergentes", base[base.AE == 0], "omega_mp_dm"), ("omega em nivel", base, "omega_mp_L1")]:
    ds = t5_frame(sub, "s_gasto", w)
    try:
        r = ols_wcr(ds, lead_sum(p, "m_net", 2).loc[ds.index], T5C, "sx_w_sb", +1); rec("T5", nome, 2, "theta", +1, r, "robustez")
    except Exception as e:
        rows.append(dict(teste="T5", variante=nome, h=2, termo="theta", papel="robustez", nota=f"falhou: {e}"))
r = dk(d, lead_sum(p, "m_net", 2).loc[d.index], T5C, "sx_w_sb"); rec("T5", "Driscoll-Kraay", 2, "theta", +1, dict(coef=r["coef"], t=r["t"], p_boot_bi=r["p_bi"]), "robustez")
# celulas informativas
inf = d.dropna(subset=["sx", "sb", "w"]); cells = dict(obs_com_choque_e_sb=len(inf), paises=inf.iso2.nunique(),
    obs_com_omega_dm_nao_zero=int((inf.w.abs() > 1e-9).sum()), paises_com_variacao_omega=int(inf.groupby("iso2").w.apply(lambda x: (x.abs() > 1e-9).any()).sum()))

# ------------------------------------------------------------------ T6
for h in range(3):
    d6 = base.copy(); d6["sx"] = d6.s_gasto; d6["w"] = d6.omega_mp_dm; d6["sx_w"] = d6.sx * d6.w
    r = ols_wcr(d6, lead_change(p, "z", h).loc[d6.index], ["sx", "sx_w", "w"] + CTRL_T1, "sx_w", -1)
    rec("T6", "principal", h, "gamma", -1, r, "secundario")

# ------------------------------------------------------------------ estudo de eventos
p["msum2"] = lead_sum(p, "m_net", 2)
om = p[["iso2", "year", "omega_mp"]].dropna().sort_values(["iso2", "year"])
om["d"] = om.groupby("iso2").omega_mp.diff()
ev = om[om.d.abs() >= 0.25][["iso2", "year", "d"]]
evs = []
for i, g in ev.groupby("iso2"):
    last = -99
    for _, r_ in g.iterrows():
        if r_.year - last >= 3:
            evs.append(dict(iso2=i, ano=int(r_.year), d=r_.d)); last = r_.year
        else:
            evs[-1]["d"] += r_.d
evs = pd.DataFrame(evs)
nunca = set(om.iso2) - set(ev.iso2)
shock_ok = p.dropna(subset=["s_gasto"])[["iso2", "year"]]
def janela(e, a, b):
    return shock_ok[(shock_ok.iso2 == e.iso2) & (shock_ok.year >= e.ano + a) & (shock_ok.year <= e.ano + b)]
evs["obs_choque_pre"] = [len(janela(e, -3, -1)) for e in evs.itertuples()]
evs["obs_choque_pos"] = [len(janela(e, 0, 3)) for e in evs.itertuples()]
evs_ok = evs[(evs.obs_choque_pre > 0) & (evs.obs_choque_pos > 0)]
viavel = len(evs_ok) >= 10

def empilha(evs_use, a, b, post_from):
    st = []
    for k, e in enumerate(evs_use.itertuples()):
        for paises, trat in [([e.iso2], 1), (sorted(nunca), 0)]:
            s_ = p[p.iso2.isin(paises) & (p.year >= e.ano + a) & (p.year <= e.ano + b)].copy()
            s_["fe_i"] = f"{k}_" + s_.iso2; s_["fe_t"] = s_.year; s_["ev"] = k
            s_["post_dw"] = trat * (s_.year >= e.ano + post_from) * e.d
            st.append(s_)
    st = pd.concat(st)
    st["sx"] = st.s_gasto; st["sx_post_dw"] = st.sx * st.post_dw
    st["y"] = st["msum2"]   # soma t..t+2 calculada no painel completo
    return st

evento = {}
if viavel:
    st = empilha(evs_ok, -3, 3, 0)
    r = ols_wcr(st, st.y, ["sx", "sx_post_dw", "post_dw"] + CTRL_M, "sx_post_dw", +1, cl_col="iso2")
    rows.append(dict(teste="Eventos", variante="principal", h=2, termo="delta", sinal_previsto="+", papel="secundario", **r))
    stp = empilha(evs_ok, -6, -1, -3)
    r = ols_wcr(stp, stp.y, ["sx", "sx_post_dw", "post_dw"] + CTRL_M, "sx_post_dw", +1, cl_col="iso2")
    rows.append(dict(teste="Eventos", variante="placebo (pre-reforma, evento falso em t-3)", h=2, termo="delta", sinal_previsto="0", papel="secundario", **r))

out = pd.DataFrame(rows)
# Holm nos dois primarios
prim = out[out.papel == "primario"].copy()
ps = prim.p_boot_uni.values; order = np.argsort(ps); holm = np.empty_like(ps)
m_ = len(ps); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m_ - rank) * ps[i])); holm[i] = run
out.loc[prim.index, "p_holm"] = holm
out.to_csv(f"{P}/prespec_resultados.csv", index=False)
evs.to_csv(f"{P}/prespec_reformas.csv", index=False)

with open(f"{P}/prespec_resultados.txt", "w") as f:
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    cols = ["teste", "variante", "h", "termo", "sinal_previsto", "papel", "coef", "se", "t", "p_boot_uni", "p_boot_bi", "p_holm", "N", "paises"]
    f.write(out.reindex(columns=cols).round(4).to_string(index=False) + "\n\n")
    f.write(f"T5 celulas informativas: {cells}\n")
    f.write(f"Reformas (|d omega_mp| >= 0.25): {len(evs)}; com choque antes e depois: {len(evs_ok)}; viavel: {viavel}\n")
    f.write(evs.to_string(index=False) + "\n")
print(open(f"{P}/prespec_resultados.txt").read())
