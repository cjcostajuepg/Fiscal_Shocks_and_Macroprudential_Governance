"""Figuras dos contrafactuais (exp_contra.m), em inglês e português."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
SC = [("estatutario", "#7a7a7a", "-", 1.6), ("estimado", "#257de0", "-", 2.0), ("phiB10", "#f47230", "--", 2.0)]
LAB = {"en": {"estatutario": "Statutory regulator ($\\omega$ = 0)", "estimado": "Estimated ($\\omega$ = 0.75, $\\phi_B$ = 0)",
              "phiB10": "$\\omega$ = 0.75 with bond channel ($\\phi_B$ = 10)",
              "cy": "Household credit gap (% dev.)", "LTV": "LTV limit (% dev.)", "by": "Debt-to-GDP (% dev.)",
              "R_B": "Government bond rate (pp, annualized)", "q": "Quarters after the start of the episode"},
       "pt": {"estatutario": "Regulador estatutário ($\\omega$ = 0)", "estimado": "Estimado ($\\omega$ = 0,75, $\\phi_B$ = 0)",
              "phiB10": "$\\omega$ = 0,75 com canal de títulos ($\\phi_B$ = 10)",
              "cy": "Hiato do crédito às famílias (% desvio)", "LTV": "Limite de LTV (% desvio)", "by": "Dívida/PIB (% desvio)",
              "R_B": "Taxa dos títulos públicos (p.p. anuais)", "q": "Trimestres desde o início do episódio"}}
h = pd.read_csv("contra_hist.csv"); h["date"] = pd.period_range("1995Q1", periods=100, freq="Q").to_timestamp().tolist() * 4
e = pd.read_csv("contra_estresse.csv")
for lg, L in LAB.items():
    dec = (lambda x, p: f"{x:g}".replace(".", ",")) if lg == "pt" else (lambda x, p: f"{x:g}")
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
    for j, v in enumerate(["cy", "LTV"]):
        a = ax[j]
        for c, col, ls, lw in SC:
            d = h[h.cenario == c]; a.plot(d.date, d[v], color=col, ls=ls, lw=lw, label=L[c])
        a.axhline(0, color="#888888", lw=0.8)
        a.axvspan(pd.Timestamp("2003-01-01"), pd.Timestamp("2007-12-31"), color="#eeeeee", zorder=0)
        a.set_title(L[v], fontsize=9.5, loc="left"); a.yaxis.set_major_formatter(mt.FuncFormatter(dec))
    hh, ll = ax[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"../paper_{lg}/figures/fig_contra_hist.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    for j, v in enumerate(["by", "cy", "R_B"]):
        a = ax[j]
        for c, col, ls, lw in SC:
            d = e[e.cenario == c].sort_values("t"); y = d[v] * (4 if v == "R_B" else 1)
            a.plot(d.t, y, color=col, ls=ls, lw=lw, label=L[c])
        a.axhline(0, color="#888888", lw=0.8); a.axvspan(1, 8, color="#eeeeee", zorder=0)
        a.set_title(L[v], fontsize=9.5, loc="left"); a.set_xlabel(L["q"], fontsize=8.5)
        a.yaxis.set_major_formatter(mt.FuncFormatter(dec))
    hh, ll = ax[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(f"../paper_{lg}/figures/fig_contra_estresse.pdf")
    plt.close("all")
print("ok")
