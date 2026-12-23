"""Robustez pedida pelo parecer de 9/dez/2026 (fato estilizado, Tabela 2).
A. decomposicao conjunta dentro/entre: sG*(w_{t-1}-wbar_i) e sG*wbar_i na mesma regressao; e inclinacoes por pais.
B. efeitos marginais com IC (CR1): resposta para reformas de 0,25 e 0,50; resposta total por nivel de omega (especificacao em nivel).
C. leave-one-out por pais e por reforma (retira janela de +-3 anos da reforma).
D. choques alternativos: despesa primaria, despesa real, sem 2020-21, sem controle do PIB nominal.
E. LP na amostra e janela do estudo de eventos.
F. Prop. 3: diferenca liquidez - capital nas respostas normalizadas (empilhado, cluster por pais).
Saidas: robustez_parecer.csv, rob_marginais.csv, rob_loo.csv
"""
import numpy as np, pandas as pd
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
ch2 = pd.read_csv(f"{P}/choques_fiscais_weo.csv")[["iso3", "year", "s_gasto_prim", "s_gasto_real"]]
p = p.merge(ch2, on=["iso3", "year"], how="left")
for v in ["s_gasto_prim", "s_gasto_real"]:
    lo, hi = p[v].quantile([.01, .99]); p[v] = p[v].clip(lo, hi)
_ev = src[src.index("# ------------------------------------------------------------------ estudo de eventos"):src.index("evento = {}")]
exec(_ev)
p["wbar"] = p.groupby("iso2").omega_mp_L1.transform("mean")
base = p[(p.year >= 2006) & (p.year <= 2024)].copy(); base["fe_i"] = base.iso2; base["fe_t"] = base.year
H = 2


def ols_v(df, y, cols, cl_col="fe_i"):
    d = df.assign(_y=y).dropna(subset=["_y"] + cols + ["fe_i", "fe_t"]).reset_index(drop=True)
    X = fe_design(d, cols); yv = d["_y"].values
    A = np.linalg.pinv(X.values); b = A @ yv; u = yv - X.values @ b
    gid = pd.factorize(d[cl_col])[0]; Gn = gid.max() + 1; n, k = X.shape
    S = pd.DataFrame(A.T * u[:, None]).groupby(gid).sum().values      # G x k
    V = S.T @ S * Gn / (Gn - 1) * (n - 1) / (n - k)
    return pd.Series(b, X.columns), pd.DataFrame(V, X.columns, X.columns), n, Gn


def lin(b, V, w):
    w = pd.Series(w); est = float((b[w.index] * w).sum()); se = float(np.sqrt(w @ V.loc[w.index, w.index] @ w))
    return est, se


rows = []
def add(bloco, var, termo, r):
    rows.append(dict(bloco=bloco, variante=var, termo=termo, **{k: r[k] for k in ["coef", "se", "p_boot_bi", "N", "paises"]}))


def frame(d, s="s_gasto", w="omega_mp_dm"):
    d = d.copy(); d["sx"] = d[s]; d["w"] = d[w]; d["sx_w"] = d.sx * d.w; return d

yM = lambda h: lead_sum(p, "m_net", h)

# ---------------- A. decomposicao
for h in range(3):
    d = base.copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm
    d["sx_wW"] = d.sx * d.omega_mp_dm; d["sx_wB"] = d.sx * d.wbar
    cols = ["sx", "sx_wW", "sx_wB", "w"] + CTRL_M
    for t in ["sx_wW", "sx_wB"]:
        add("A conjunta", f"h={h}", t, ols_wcr(d, yM(h).loc[d.index], cols, t, +1))
# inclinacoes por pais (absorvem todo o componente entre paises)
d = frame(base); dums = pd.get_dummies(d.iso2, prefix="sl", dtype=float)
sl = dums.mul(d.sx, axis=0); sl = sl.iloc[:, 1:]; d = pd.concat([d, sl], axis=1)
add("A inclinacoes por pais", "h=2", "sx_w", ols_wcr(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + list(sl.columns) + CTRL_M, "sx_w", +1))

# ---------------- B. efeitos marginais
marg = []
for h in range(3):
    d = frame(base); b, V, n, G = ols_v(d, yM(h).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M)
    for dw in [-0.5, -0.25, 0, 0.25, 0.5]:
        e, s = lin(b, V, {"sx": 1, "sx_w": dw}); marg.append(dict(espec="dentro", h=h, omega=dw, tipo="resposta total", est=e, se=s))
    for dw in [0.25, 0.5]:
        e, s = lin(b, V, {"sx_w": dw}); marg.append(dict(espec="dentro", h=h, omega=dw, tipo="diferenca por reforma", est=e, se=s))
    d = frame(base, w="omega_mp_L1"); b, V, n, G = ols_v(d, yM(h).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M)
    for w in [0, 0.25, 0.5, 0.75, 1.0]:
        e, s = lin(b, V, {"sx": 1, "sx_w": w}); marg.append(dict(espec="nivel", h=h, omega=w, tipo="resposta total", est=e, se=s))
    # conjunta: resposta de um pais com wbar dado, na sua governanca media e apos reforma
    d = base.copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm; d["sx_wW"] = d.sx * d.omega_mp_dm; d["sx_wB"] = d.sx * d.wbar
    b, V, n, G = ols_v(d, yM(h).loc[d.index], ["sx", "sx_wW", "sx_wB", "w"] + CTRL_M)
    for w in [0, 0.25, 0.5, 0.75, 1.0]:
        e, s = lin(b, V, {"sx": 1, "sx_wB": w}); marg.append(dict(espec="conjunta (entre)", h=h, omega=w, tipo="resposta total", est=e, se=s))
marg = pd.DataFrame(marg); marg["lo90"] = marg.est - 1.645 * marg.se; marg["hi90"] = marg.est + 1.645 * marg.se
marg.to_csv(f"{P}/rob_marginais.csv", index=False)
# distribuicao observada de omega_mp_dm (para o texto)
dd = frame(base).dropna(subset=["sx", "w"]); q = dd.w[dd.w.abs() > 1e-9].quantile([.05, .25, .5, .75, .95])

# ---------------- C. leave-one-out
loo = []
d0 = frame(base)
for c in sorted(d0.iso2.unique()):
    d = d0[d0.iso2 != c]; b, V, n, G = ols_v(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M)
    loo.append(dict(tipo="pais", retirado=c, coef=b["sx_w"], se=np.sqrt(V.loc["sx_w", "sx_w"])))
for e in evs.itertuples():
    d = d0[~((d0.iso2 == e.iso2) & (d0.year.between(e.ano - 3, e.ano + 3)))]
    b, V, n, G = ols_v(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M)
    loo.append(dict(tipo="reforma", retirado=f"{e.iso2} {e.ano}", coef=b["sx_w"], se=np.sqrt(V.loc["sx_w", "sx_w"])))
loo = pd.DataFrame(loo); loo["t"] = loo.coef / loo.se; loo.to_csv(f"{P}/rob_loo.csv", index=False)

# ---------------- D. choques alternativos (h = 2)
for nome, s, sub, ctrl in [("despesa primaria", "s_gasto_prim", base, CTRL_M), ("despesa real", "s_gasto_real", base, CTRL_M),
                           ("sem 2020-21", "s_gasto", base[~base.year.isin([2020, 2021])], CTRL_M),
                           ("sem controle PIB nominal", "s_gasto", base, [c for c in CTRL_M if c != "s_pibnom"]),
                           ("despesa real sem 2020-21", "s_gasto_real", base[~base.year.isin([2020, 2021])], CTRL_M)]:
    d = frame(sub, s)
    add("D choques", nome, "sx_w", ols_wcr(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + ctrl, "sx_w", +1))
    add("D choques", nome, "sx", ols_wcr(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + ctrl, "sx", -1))

# ---------------- E. LP na amostra do estudo de eventos
st = empilha(evs_ok, -3, 3, 0)
st["sx"] = st.s_gasto; st["w"] = st.omega_mp_dm; st["sx_w"] = st.sx * st.w
st["sx_post"] = st.sx * st.post_dw
add("E amostra do evento", "LP continua (sx*omega_dm)", "sx_w", ols_wcr(st, st.msum2, ["sx", "sx_w", "w"] + CTRL_M, "sx_w", +1, cl_col="iso2"))
add("E amostra do evento", "evento (sx*pos*dw)", "sx_post", ols_wcr(st, st.msum2, ["sx", "sx_post", "post_dw"] + CTRL_M, "sx_post", +1, cl_col="iso2"))
# mesma janela, painel nao empilhado: apenas paises com reforma, anos +-3
win = pd.concat([base[(base.iso2 == e.iso2) & base.year.between(e.ano - 3, e.ano + 3)] for e in evs_ok.itertuples()] +
                [base[base.iso2.isin(nunca)]]).drop_duplicates(["iso2", "year"])
d = frame(win); add("E amostra do evento", "LP painel, janelas +-3", "sx_w", ols_wcr(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M, "sx_w", +1))
# LP completa so com paises com reforma
d = frame(base[base.iso2.isin(evs_ok.iso2)]); add("E amostra do evento", "LP so paises com reforma", "sx_w", ols_wcr(d, yM(2).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M, "sx_w", +1))

# ---------------- F. Prop. 3: liquidez - capital, respostas normalizadas
d = frame(base)
st2 = []
for g in ["liquidez", "capital"]:
    y = lead_sum(p, f"m_{g}", 2).loc[d.index]; y = y / y.std()
    t = d.assign(_yy=y, grp=g); st2.append(t)
st2 = pd.concat(st2).reset_index(drop=True)
X0 = ["sx", "sx_w", "w"] + CTRL_M
for c in X0:
    st2[c + "_L"] = st2[c] * (st2.grp == "liquidez")
st2["fe_i"] = st2.iso2 + "_" + st2.grp; st2["fe_t"] = st2.year.astype(str) + "_" + st2.grp
st2["cl"] = st2.iso2
add("F Prop. 3", "liquidez - capital (normalizado)", "sx_w_L",
    ols_wcr(st2, st2._yy, X0 + [c + "_L" for c in X0], "sx_w_L", +1, cl_col="cl"))

out = pd.DataFrame(rows); out.to_csv(f"{P}/robustez_parecer.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
print("\nomega_dm (nao zero) quantis:", q.round(3).to_dict())
print(marg.round(3).to_string(index=False))
print(loo.describe().round(3)); print(loo.sort_values("coef").head(4).round(3)); print(loo.sort_values("coef").tail(3).round(3))
