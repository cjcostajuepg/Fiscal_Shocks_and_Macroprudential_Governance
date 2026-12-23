"""Choques fiscais por erro de previsao do WEO (Auerbach-Gorodnichenko; Abiad et al.).

Para o ano t, a previsao vem da edicao de outubro de t-1 e o efetivo da edicao de outubro de t+1
(primeira estimativa, menos sujeita a revisoes). Sem a edicao t+1, usa a base WEO mais recente (weo.csv).

Choques:
  s_gasto  = log(GGX efetivo) - log(GGX previsto), em %: surpresa no gasto nominal do governo geral
  s_receita = -(log(GGR efetivo) - log(GGR previsto)), em %: surpresa expansionista na receita
  s_saldo  = -(GGXCNL_NGDP efetivo - previsto): surpresa expansionista no resultado nominal (p.p. do PIB)
  s_prim   = -(GGXONLB_NGDP efetivo - previsto): idem para o resultado primario
  s_pib    = NGDP_RPCH efetivo - previsto: surpresa de crescimento (controle)
  s_pibnom = log(NGDP efetivo) - log(NGDP previsto), em %: surpresa do PIB nominal (controle)
Saida: choques_fiscais_weo.csv
"""
import glob, re, numpy as np, pandas as pd

DIR = "../data/weo/vintages"
COD = ["GGX", "GGR", "GGXCNL_NGDP", "GGXONLB_NGDP", "NGDP_RPCH", "NGDP"]


def le_edicao(path):
    head = open(path, "rb").read(4)
    enc = "utf-16-le" if head[1:2] == b"\x00" else "latin-1"   # edicao 2020 vem em UTF-16 sem BOM
    d = pd.read_csv(path, sep="\t", encoding=enc, low_memory=False, thousands=",")
    d = d[d["WEO Subject Code"].isin(COD)]
    anos = [c for c in d.columns if str(c).isdigit()]
    long = d.melt(id_vars=["ISO", "WEO Subject Code"], value_vars=anos, var_name="year", value_name="v")
    long["year"] = long.year.astype(int)
    long["v"] = pd.to_numeric(long.v.astype(str).str.replace(",", ""), errors="coerce")
    out = long.pivot_table(index=["ISO", "year"], columns="WEO Subject Code", values="v")
    return out.reindex(columns=COD).reset_index()   # algumas edicoes nao trazem todas as series


ed = {}
for f in sorted(glob.glob(f"{DIR}/weo*all.xls")):
    ano = int(re.search(r"weo(?:oct|sep)(\d{4})all", f, re.I).group(1))   # 2011: edicao de setembro
    ed[ano] = le_edicao(f)
print("edicoes de outubro:", sorted(ed))

# base mais recente como fallback para o efetivo
w = pd.read_csv("../data/weo/weo.csv", low_memory=False)
w["ISO"] = w.SERIES_CODE.str.split(".").str[0]; w["code"] = w.SERIES_CODE.str.split(".").str[1]
w = w[w.code.isin(COD)]
yrs = [c for c in w.columns if c.isdigit()]
lw = w.melt(id_vars=["ISO", "code"], value_vars=yrs, var_name="year", value_name="v")
lw["year"] = lw.year.astype(int); lw["v"] = pd.to_numeric(lw.v, errors="coerce")
recente = lw.pivot_table(index=["ISO", "year"], columns="code", values="v").reset_index()

rows = []
for e, prev in ed.items():
    t = e + 1
    fc = prev[prev.year == t].set_index("ISO")
    if (e + 2) in ed:
        ac = ed[e + 2][ed[e + 2].year == t].set_index("ISO"); fonte = f"out/{e+2}"
    else:
        ac = recente[recente.year == t].set_index("ISO"); fonte = "WEO recente"
    j = fc.join(ac, lsuffix="_p", rsuffix="_e", how="inner")
    out = pd.DataFrame(index=j.index)
    out["year"] = t
    out["s_gasto"] = 100 * (np.log(j.GGX_e) - np.log(j.GGX_p))
    out["s_receita"] = -100 * (np.log(j.GGR_e) - np.log(j.GGR_p))   # receita abaixo do previsto = expansionista
    out["s_saldo"] = -(j.GGXCNL_NGDP_e - j.GGXCNL_NGDP_p)
    out["s_prim"] = -(j.GGXONLB_NGDP_e - j.GGXONLB_NGDP_p)
    out["s_pib"] = j.NGDP_RPCH_e - j.NGDP_RPCH_p
    out["s_pibnom"] = 100 * (np.log(j.NGDP_e) - np.log(j.NGDP_p))
    # despesa primaria: GGX menos juros, juros = (resultado primario - resultado nominal) em % do PIB
    gp_e = j.GGX_e - (j.GGXONLB_NGDP_e - j.GGXCNL_NGDP_e) / 100 * j.NGDP_e
    gp_p = j.GGX_p - (j.GGXONLB_NGDP_p - j.GGXCNL_NGDP_p) / 100 * j.NGDP_p
    out["s_gasto_prim"] = 100 * (np.log(gp_e) - np.log(gp_p))
    # despesa real: surpresa nominal menos a surpresa do deflator do PIB (aprox. s_pibnom - s_pib)
    out["s_gasto_real"] = out["s_gasto"] - (out["s_pibnom"] - out["s_pib"])
    out["fonte_efetivo"] = fonte
    rows.append(out.reset_index().rename(columns={"ISO": "iso3"}))
ch = pd.concat(rows)
ch.to_csv("./choques_fiscais_weo.csv", index=False)
if __name__ == "__main__":
    print(ch.groupby("year")[["s_gasto", "s_saldo", "s_pib"]].agg(["count", "mean", "std"]).round(2))
