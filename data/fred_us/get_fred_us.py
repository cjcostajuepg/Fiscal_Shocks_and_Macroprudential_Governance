"""Download the US series used to build the DSGE observables from FRED (St. Louis Fed).

All series are aggregated to quarterly frequency by FRED itself (average of the period).
Output: fred_us_quarterly_full.csv (1960Q1-2020Q4), the same layout as fred_us_quarterly.csv
plus the S&P CoreLogic Case-Shiller index (CSUSHPISA), which is not redistributed in this package
because it is copyrighted by S&P Dow Jones Indices.

Usage:  python3 get_fred_us.py
Note: FRED series are revised over time; see README for the vintage used in the paper (downloaded 10 Dec 2026).
"""
import io, urllib.request
import pandas as pd

SERIES = ["GDPC1", "PCECC96", "GDPDEF", "FEDFUNDS", "HHMSDODNS", "GDP", "CSUSHPISA", "FYGFGDQ188S", "GCEC1"]
URL = ("https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&fq=Quarterly&fam=avg"
       "&cosd=1960-01-01&coed=2020-10-01")

out = []
for s in SERIES:
    txt = urllib.request.urlopen(URL.format(s=s), timeout=60).read().decode()
    d = pd.read_csv(io.StringIO(txt))
    d.columns = ["date", s]
    d[s] = pd.to_numeric(d[s], errors="coerce")
    out.append(d.set_index("date"))
    print(s, d[s].notna().sum(), "obs")
pd.concat(out, axis=1).to_csv("fred_us_quarterly_full.csv")
print("written fred_us_quarterly_full.csv")
