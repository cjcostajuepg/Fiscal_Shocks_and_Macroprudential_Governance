"""Painel internacional (sem a parte fiscal, que depende do WEO).

Saida: painel_trimestral.csv (z por pais) e painel_anual_parcial.csv com:
  z        hiato credito privado/PIB (HP unilateral, lambda 400.000, 40 trimestres minimos), media anual
  z_house  hiato do log do preco real de imoveis (mesmo filtro), media anual
  m_tight, m_ease, m_net  acoes iMaPP no ano (17 instrumentos)
  omega    1 - CBIE (Romelli 2025); omega_lend = 1 - subindice de limites ao credito ao governo
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

IM = "../data/imapp/iMaPP_database-2025-9-29.xlsx"


def hp_onesided(x, lam=400_000, min_obs=40):
    x = x.dropna()
    gap = pd.Series(np.nan, index=x.index)
    for i in range(min_obs, len(x) + 1):
        gap.iloc[i - 1] = x.iloc[i - 1] - hpfilter(x.iloc[:i].values, lamb=lam)[1][-1]
    return gap


bis = pd.read_csv("../data/bis/bis_credito_paises.csv", parse_dates=["date"])
bis = bis[bis.pais != "XM"]
rows = []
for (p, s), d in bis.groupby(["pais", "serie"]):
    x = d.set_index("date")["valor"].sort_index()
    if s == "imoveis_real":
        x = 100 * np.log(x)
    g = hp_onesided(x)
    rows.append(pd.DataFrame({"date": g.index, "iso2": p, "var": {"credito_privado": "z", "credito_familias": "z_hh",
                                                                    "imoveis_real": "z_house"}[s], "valor": g.values}))
    lv = pd.DataFrame({"date": x.index, "iso2": p, "var": s, "valor": x.values})
    rows.append(lv)
q = pd.concat(rows).pivot_table(index=["iso2", "date"], columns="var", values="valor").reset_index()
q.to_csv("./painel_trimestral.csv", index=False)
q["year"] = q.date.dt.year
ann = q.groupby(["iso2", "year"])[["z", "z_hh", "z_house", "credito_privado"]].mean().reset_index()

# ---- iMaPP anual ----
im = pd.read_excel(IM, sheet_name="MaPP_T").merge(
    pd.read_excel(IM, sheet_name="MaPP_L"), on=["Country", "ifscode", "iso3", "iso2", "AE", "EMDE", "Year", "Month"])
tc = [c for c in im.columns if c.endswith("_T") and not c.startswith("SUM")]
lc = [c for c in im.columns if c.endswith("_L") and not c.startswith("SUM")]
im["m_tight"] = (im[tc] != 0).sum(axis=1); im["m_ease"] = (im[lc] != 0).sum(axis=1)
ima = im.groupby(["iso2", "iso3", "Year", "AE"])[["m_tight", "m_ease"]].sum().reset_index().rename(columns={"Year": "year"})
ima["m_net"] = ima.m_tight - ima.m_ease

# ---- CBIE ----
cb = pd.read_csv("../data/romelli/CBIData_Romelli_2025.csv")
cb["omega"] = 1 - cb.cbie_index
cb["omega_lend"] = 1 - cb.cbie_lending
cb["omega_board"] = 1 - cb.cbie_board

pan = ann.merge(ima, on=["iso2", "year"], how="left")
iso = ima[["iso2", "iso3"]].drop_duplicates()
pan = pan.drop(columns="iso3").merge(iso, on="iso2", how="left")
pan = pan.merge(cb[["iso_a3", "year", "omega", "omega_lend", "omega_board"]].rename(columns={"iso_a3": "iso3"}),
                on=["iso3", "year"], how="left")
pan.to_csv("./painel_anual_parcial.csv", index=False)

if __name__ == "__main__":
    s = pan[(pan.year >= 1990) & (pan.year <= 2023)]
    print("paises:", s.iso2.nunique(), " obs 1990-2023:", len(s))
    print(s[["z", "z_house", "m_net", "omega"]].notna().sum().to_dict())
    print(s[["z", "m_net", "m_tight", "m_ease", "omega", "omega_lend"]].describe().round(2).T)
    w = s.groupby("iso2").omega.agg(["min", "max"]); print("paises com variacao em omega:", int((w["max"] - w["min"] > 0.01).sum()))
