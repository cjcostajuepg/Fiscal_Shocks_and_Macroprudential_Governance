"""Figures for the governance DSGE experiments (FT_GOV.mod, exp_gov.m)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
VF=FuncFormatter(lambda x,p: (f"{x:g}").replace(".",",").replace("-","−"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
BLUES = {0: "#a9c8f0", 5: "#6fa3e6", 10: "#257de0", 20: "#0f4c99"}
m = pd.read_csv("exp_gov_mapa.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for k, (c, tit) in enumerate([("gasto", "Choque de gasto (+1 dp)"), ("corte_tributo", "Corte do tributo lump-sum (1 dp)")]):
    a = ax[k]
    for ph, col in BLUES.items():
        d = m[(m.choque == c) & (m.phiB == ph)].sort_values("omega")
        a.plot(d.omega, d.aperto_ltv_acum8, color=col, lw=2, label=f"canal de títulos $\\phi_B$ = {ph:g}")
    a.axhline(0, color="#888888", lw=0.8); a.axvline(0.75, color="#888888", lw=0.8, ls=":")
    a.text(0.74, a.get_ylim()[1] * 0.95, "EUA, $\\omega$ = 0,75", ha="right", va="top", fontsize=8, color="#555555")
    a.xaxis.set_major_formatter(VF); a.yaxis.set_major_formatter(VF)
    a.set_title(tit, fontsize=10, loc="left"); a.set_xlabel("Peso do Tesouro $\\omega$")
    a.set_ylabel("Aperto acumulado do LTV, 8 trim. (%)" if k == 0 else "")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("../paper_pt/figures/fig_gov_mapa_pt.pdf")

r = pd.read_csv("exp_gov_irfs.csv")
fig, ax = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True)
for i, (c, tit) in enumerate([("gasto", "Choque de gasto"), ("corte_tributo", "Corte de tributo")]):
    for j, (v, lab) in enumerate([("cy", "Crédito/PIB (desvio %)"), ("LTV", "LTV (desvio %)")]):
        a = ax[i, j]
        for ph, col, ls, nm in [(0, "#257de0", "-", "Estimado ($\\phi_B$ = 0)"), (10, "#f47230", "--", "Com canal de títulos ($\\phi_B$ = 10)")]:
            d = r[(r.choque == c) & (r.phiB == ph) & (r["var"] == v)].sort_values("h")
            a.plot(d.h, d.valor, color=col, ls=ls, lw=2, label=nm)
        a.axhline(0, color="#888888", lw=0.8); a.yaxis.set_major_formatter(VF)
        a.set_title(f"{tit}: {lab}", fontsize=9.5, loc="left")
        if i == 1: a.set_xlabel("Trimestres")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("../paper_pt/figures/fig_gov_irfs_pt.pdf")
print("ok")
