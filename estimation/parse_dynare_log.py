"""Extract the convergence diagnostics reported in Table D.x (tab_diag) from the Dynare log of the MCMC run.

Input : FT_DSGE_estim.log (Dynare 6.3 log of the two 250,000-draw chains)
Output: diag_longas.csv with, per parameter,
        if1, if2   inefficiency factors (chains 1 and 2)
        ess1, ess2 effective sample size = 175,000 retained draws / inefficiency factor
        p0_c, p4_c, p8_c  Geweke p-values without taper and with 4% and 8% tapers, chain c
Usage : python3 parse_dynare_log.py
"""
import re
import pandas as pd

KEEP = 175000
lines = open("FT_DSGE_estim.log", encoding="latin-1").read().splitlines()

i = next(k for k, l in enumerate(lines) if l.startswith("MCMC Inefficiency factors per block")) + 2
ineff = {}
while lines[i].strip():
    p, a, b = lines[i].split()
    ineff[p] = (float(a), float(b))
    i += 1

gew = {1: {}, 2: {}}
for c in (1, 2):
    k = next(k for k, l in enumerate(lines) if re.match(rf"Geweke .* for chain {c}\.", l)) + 3
    while k < len(lines) and lines[k].strip():
        f = lines[k].split()
        gew[c][f[0]] = (float(f[3]), float(f[4]), float(f[5]))
        k += 1

rows = []
for p, (a, b) in ineff.items():
    rows.append(dict(parametro=p, if1=a, if2=b, ess1=KEEP / a, ess2=KEEP / b,
                     p0_1=gew[1][p][0], p4_1=gew[1][p][1], p8_1=gew[1][p][2],
                     p0_2=gew[2][p][0], p4_2=gew[2][p][1], p8_2=gew[2][p][2]))
pd.DataFrame(rows).to_csv("diag_longas.csv", index=False)
print(f"{len(rows)} parameters; ESS range {min(min(r['ess1'], r['ess2']) for r in rows):.0f}-"
      f"{max(max(r['ess1'], r['ess2']) for r in rows):.0f}")
