"""Robustez do resultado de caudas com omega_mp (entre paises)."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import bloco_d as B   # reaproveita funcoes e dados (roda o script base uma vez)
q, a, hill, reg, perm_p = B.q, B.a, B.hill, B.reg, B.perm_p

def stats(y0, y1, wcol, zcol="z", excl_years=()):
    rows = []
    for c, d in q[(q.year >= y0) & (q.year <= y1) & (~q.year.isin(excl_years))].groupby("iso2"):
        z = d.sort_values("date")[zcol].dropna().values
        if len(z) < 30: continue
        an = a[(a.iso2 == c) & (a.year >= y0) & (a.year <= y1)]
        rows.append(dict(iso2=c, lsd=np.log(np.std(z)), kurt=pd.Series(z).kurt(), hill=hill((z - z.mean()) / z.std()),
                         w=an[wcol].mean(), g_mu=an.g.mean(), g_sd=an.g.std(), cred=np.log(an.credito_privado.mean())))
    s = pd.DataFrame(rows).merge(B.iso, on="iso2").dropna(subset=["w", "g_sd", "cred", "AE"]).reset_index(drop=True)
    return s

ctrl = ["AE", "cred", "g_mu", "g_sd"]
casos = [("base 2006-2023", dict(y0=2006, y1=2023, wcol="omega_mp"), None),
         ("sem Irlanda", dict(y0=2006, y1=2023, wcol="omega_mp"), lambda s: s[s.iso2 != "IE"]),
         ("sem 2008-2009", dict(y0=2006, y1=2023, wcol="omega_mp", excl_years=(2008, 2009)), None),
         ("so avancados", dict(y0=2006, y1=2023, wcol="omega_mp"), lambda s: s[s.AE == 1]),
         ("so emergentes", dict(y0=2006, y1=2023, wcol="omega_mp"), lambda s: s[s.AE == 0]),
         ("componente A (decisor)", dict(y0=2006, y1=2023, wcol="A_decisor"), None),
         ("componente B (comite)", dict(y0=2006, y1=2023, wcol="B_comite"), None),
         ("credito as familias", dict(y0=2006, y1=2023, wcol="omega_mp", zcol="z_hh"), None),
         ("janela 1995-2023, omega_mp de 2005 retroagido", dict(y0=1995, y1=2023, wcol="omega_mp"), None)]
rows = []
for nome, kw, filt in casos:
    s = stats(**kw)
    if filt is not None: s = filt(s).reset_index(drop=True)
    xs = ["w"] + [c for c in ctrl if s[c].nunique() > 1]
    for y in ["lsd", "kurt", "hill"]:
        ss = s.dropna(subset=[y]).reset_index(drop=True)
        r = reg(ss, y, xs); b, p1, p2 = perm_p(ss, y, xs, "w", n=500)
        rows.append([nome, y, len(ss), round(b, 2), round(r.tvalues["w"], 2), round(p2, 3)])
T = pd.DataFrame(rows, columns=["especificacao", "estatistica", "N", "coef omega", "t", "p perm. bi"])
print(T.pivot_table(index="especificacao", columns="estatistica", values=["coef omega", "t", "p perm. bi"], aggfunc="first", sort=False).round(2).to_string())
T.to_csv("bloco_d_robustez.csv", index=False)
