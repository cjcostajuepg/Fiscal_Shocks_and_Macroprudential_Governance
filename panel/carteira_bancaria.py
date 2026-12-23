"""Teste da carteira bancaria (parecer, item 5): os bancos realocam para titulos publicos apos surpresas de gasto
quando o peso do Tesouro e maior?  y_{t+h} - y_{t-1} = b sG + g sG*omega_dm + omega_dm + controles + EF pais e ano.
Repressao preve: g > 0 para a fatia dos bancos na divida (Arslanalp-Tsuda) e para os creditos ao governo;
g < 0 para o credito privado dos bancos e para a taxa implicita da divida.
Atenuacao pura preve g ~ 0 nessas variaveis.
Variaveis:
  sbk   fatia dos bancos domesticos na divida bruta do governo geral (%, Arslanalp-Tsuda)
  cgov  creditos liquidos das instituicoes depositarias ao governo central (% PIB, WDI FS.AST.CGOV.GD.ZS)
  pcb   credito ao setor privado pelos bancos (% PIB, WDI FD.AST.PRVT.GD.ZS)
  qgov  cgov / (cgov + pcb) (%), so onde cgov > 0
  ri    taxa implicita da divida: juros_t / divida bruta_{t-1} (%, WEO)
Controle adicional (supply): surpresa do resultado nominal s_saldo.
Saida: carteira_resultados.csv
"""
import numpy as np, pandas as pd
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])

# WDI
rows = []
for ln in open("../data/wdi/wdi_cgov_pcbank_wide.txt"):
    k, v = ln.strip().split(":"); vals = v.split(",")
    for j, x in enumerate(vals):
        if x != "": rows.append(dict(var={"c": "cgov", "p": "pcb"}[k[0]], iso3=k[1:], year=2003 + j, v=float(x)))
wdi = pd.DataFrame(rows).pivot_table(index=["iso3", "year"], columns="var", values="v").reset_index()
wdi["qgov"] = np.where(wdi.cgov > 0, 100 * wdi.cgov / (wdi.cgov + wdi.pcb), np.nan)
# taxa implicita (WEO recente)
w = pd.read_csv("../data/weo/weo.csv", low_memory=False)
w["iso3"] = w.SERIES_CODE.str.split(".").str[0]; w["code"] = w.SERIES_CODE.str.split(".").str[1]
w = w[w.code.isin(["GGXONLB", "GGXCNL", "GGXWDG"])]
yrs = [c for c in w.columns if c.isdigit()]
lw = w.melt(id_vars=["iso3", "code"], value_vars=yrs, var_name="year", value_name="v")
lw["year"] = lw.year.astype(int); lw["v"] = pd.to_numeric(lw.v, errors="coerce")
fx = lw.pivot_table(index=["iso3", "year"], columns="code", values="v").reset_index().sort_values(["iso3", "year"])
fx["ri"] = 100 * (fx.GGXONLB - fx.GGXCNL) / fx.groupby("iso3").GGXWDG.shift(1)
fx.loc[(fx.ri < -5) | (fx.ri > 40), "ri"] = np.nan
ch = pd.read_csv(f"{P}/choques_fiscais_weo.csv")[["iso3", "year", "s_saldo"]]
p = (p.merge(wdi, on=["iso3", "year"], how="left").merge(fx[["iso3", "year", "ri"]], on=["iso3", "year"], how="left")
       .merge(ch, on=["iso3", "year"], how="left"))
lo, hi = p.s_saldo.quantile([.01, .99]); p["s_saldo"] = p.s_saldo.clip(lo, hi)
p["sbk"] = p.share_bancos
p = p.sort_values(["iso2", "year"]).reset_index(drop=True)
base = p[(p.year >= 2006) & (p.year <= 2024)].copy(); base["fe_i"] = base.iso2; base["fe_t"] = base.year
G = p.groupby("iso2")

out = []
SIGN = {"sbk": +1, "cgov": +1, "qgov": +1, "pcb": -1, "ri": -1}
for v in SIGN:
    p[f"{v}_l1"] = G[v].shift(1)
    for h in range(3):
        y = lead_change(p, v, h).loc[base.index]
        for nome, extra in [("base", []), ("+ surpresa do resultado", ["s_saldo"])]:
            d = base.copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm; d["sx_w"] = d.sx * d.w
            d[f"{v}_lag"] = p.loc[d.index, f"{v}_l1"]
            cols = ["sx", "sx_w", "w", f"{v}_lag"] + CTRL_M + extra
            for t, sg in [("sx_w", SIGN[v]), ("sx", 0)]:
                r = ols_wcr(d, y, cols, t, SIGN[v] if t == "sx_w" else +1)
                out.append(dict(var=v, h=h, espec=nome, termo=t, sinal_repressao="+" if SIGN[v] > 0 else "-", **r))
    # AE vs EM, h = 2
    y = lead_change(p, v, 2).loc[base.index]
    for g, sub in [("avancadas", base[base.AE == 1]), ("emergentes", base[base.AE == 0])]:
        d = sub.copy(); d["sx"] = d.s_gasto; d["w"] = d.omega_mp_dm; d["sx_w"] = d.sx * d.w; d[f"{v}_lag"] = p.loc[d.index, f"{v}_l1"]
        try:
            r = ols_wcr(d, y.loc[d.index], ["sx", "sx_w", "w", f"{v}_lag"] + CTRL_M, "sx_w", SIGN[v])
            out.append(dict(var=v, h=2, espec=g, termo="sx_w", sinal_repressao="+" if SIGN[v] > 0 else "-", **r))
        except Exception as e:
            print(v, g, e)
out = pd.DataFrame(out); out.to_csv(f"{P}/carteira_resultados.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
print(base[["sbk", "cgov", "pcb", "qgov", "ri"]].describe().round(2))
