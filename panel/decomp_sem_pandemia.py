"""Parecer II, exercicios 1 e 4: separar a surpresa de gasto nominal em gasto real e precos.
s_G = s_GR + s_P, com s_P = surpresa do deflator do PIB = s_pibnom - s_pib (construida antes de tratar extremos).
M^(2)_it = b1 s_GR + b2 s_P + g1 s_GR*w + g2 s_P*w + w + controles + EF;  H0: g1 = g2.
Teste de igualdade: reparametrizacao com s_G*w e s_P*w; o coeficiente de s_P*w e g2 - g1.
Tratamento de extremos: (W) winsoriza cada componente ja construido em 1/99; (T) descarta observacoes com algum
componente fora de 1/99, sem winsorizar.  Repete com despesa primaria (s_Gprim = s_GprimR + s_P).
Saida: decomp_real_precos_sem_pandemia.csv"""
import numpy as np, pandas as pd
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
raw = pd.read_csv(f"{P}/choques_fiscais_weo.csv")[["iso3", "year", "s_gasto", "s_gasto_prim", "s_pibnom", "s_pib"]]
raw = raw.rename(columns={c: c + "_raw" for c in ["s_gasto", "s_gasto_prim", "s_pibnom", "s_pib"]})
raw["sP"] = raw.s_pibnom_raw - raw.s_pib_raw
raw["sGR"] = raw.s_gasto_raw - raw.sP
raw["sGpR"] = raw.s_gasto_prim_raw - raw.sP
p = p.merge(raw[["iso3", "year", "sP", "sGR", "sGpR", "s_gasto_raw", "s_gasto_prim_raw"]], on=["iso3", "year"], how="left")
base0 = p[(p.year >= 2006) & (p.year <= 2024) & (~p.year.isin([2020, 2021]))].copy(); base0["fe_i"] = base0.iso2; base0["fe_t"] = base0.year
y = lead_sum(p, "m_net", 2)
rows = []
for nominal, real, rotulo in [("s_gasto_raw", "sGR", "despesa total"), ("s_gasto_prim_raw", "sGpR", "despesa primaria")]:
    for trat in ["W"]:
        d = base0.copy()
        comps = [real, "sP", nominal]
        if trat == "W":
            for c in comps:
                lo, hi = d[c].quantile([.01, .99]); d[c] = d[c].clip(lo, hi)
            d["sN"] = d[real] + d["sP"]              # nominal recomposto, consistente com os componentes
        else:
            ok = np.ones(len(d), bool)
            for c in comps:
                lo, hi = d[c].quantile([.01, .99]); ok &= d[c].between(lo, hi) | d[c].isna()
            d = d[ok].copy(); d["sN"] = d[nominal]
        d["w"] = d.omega_mp_dm
        d["sR_w"] = d[real] * d.w; d["sP_w"] = d.sP * d.w; d["sN_w"] = d.sN * d.w
        cols = [real, "sP", "sR_w", "sP_w", "w"] + CTRL_M
        for t in ["sR_w", "sP_w", real, "sP"]:
            r = ols_wcr(d, y.loc[d.index], cols, t, +1)
            rows.append(dict(choque=rotulo, extremos=trat, termo={"sR_w": "g1 real x w", "sP_w": "g2 precos x w", real: "b1 real", "sP": "b2 precos"}[t], **r))
        # igualdade g1 = g2: regressores sN*w e sP*w (coef de sP*w = g2 - g1)
        cols2 = [real, "sP", "sN_w", "sP_w", "w"] + CTRL_M
        r = ols_wcr(d, y.loc[d.index], cols2, "sP_w", +1)
        rows.append(dict(choque=rotulo, extremos=trat, termo="g2 - g1", **r))
        # referencia: so o nominal (recomposto) com a mesma amostra
        r = ols_wcr(d, y.loc[d.index], ["sN", "sN_w", "w"] + CTRL_M if "sN" in d else None, "sN_w", +1) if False else None
        d["sNx"] = d.sN
        r = ols_wcr(d.assign(sx=d.sN, sx_w=d.sN_w), y.loc[d.index], ["sx", "sx_w", "w"] + CTRL_M, "sx_w", +1)
        rows.append(dict(choque=rotulo, extremos=trat, termo="nominal x w (mesma amostra)", **r))
out = pd.DataFrame(rows); out.to_csv(f"{P}/decomp_real_precos_sem_pandemia.csv", index=False)
pd.set_option("display.width", 200); print(out.round(3).to_string(index=False))
print(base0[["sGR", "sP", "s_gasto_raw"]].describe().round(2)); print(base0[["sGR", "sP"]].corr().round(2))
