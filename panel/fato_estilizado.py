"""Fato estilizado (T3) com a inferencia do plano: soma de m_net de t a t+h sobre s_gasto e s_gasto x omega_mp (desvio da media do pais),
43 paises, EF pais e ano, CR1 por pais e wild cluster bootstrap restrito. Tambem omega em nivel e choque de receita.
Saida: fato_estilizado.csv"""
src = open("./prespec_testes.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ T1")])
rows = []
for w in ["omega_mp_dm", "omega_mp_L1"]:
    for s in ["s_gasto", "s_receita"]:
        for h in range(3):
            d = base.copy(); d["sx"] = d[s]; d["w"] = d[w]; d["sx_w"] = d.sx * d.w
            for term, sign in [("sx", -1), ("sx_w", +1)]:
                r = ols_wcr(d, lead_sum(p, "m_net", h).loc[d.index], ["sx", "sx_w", "w"] + CTRL_M, term, sign)
                rows.append(dict(omega=w, choque=s, h=h, termo=term, **r))
out = pd.DataFrame(rows); out.to_csv(f"{P}/fato_estilizado.csv", index=False)
print(out.round(3).to_string(index=False))
