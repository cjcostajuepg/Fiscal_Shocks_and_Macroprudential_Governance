"""Build the eight DSGE observables (Base_FT4_sa) from the raw FRED series.

Input : ../data/fred_us/fred_us_quarterly_full.csv  (run ../data/fred_us/get_fred_us.py first;
        the redistributed file fred_us_quarterly.csv lacks the copyrighted Case-Shiller index)
Output: Base_FT4_sa_rebuilt.csv / .mat and Base_FT4_semcrise_sa_rebuilt.csv / .mat, and a comparison
        with the files used in the paper (Base_FT4_sa.csv), printed to screen.

Sample 1995Q1-2019Q4 (100 quarters). Transformations:
  dy_obs  = dlog GDPC1                       (real GDP)
  dc_obs  = dlog PCECC96                     (real personal consumption)
  pi_obs  = dlog GDPDEF                      (GDP deflator inflation, quarterly)
  r_obs   = log(1 + FEDFUNDS/400)            (quarterly policy rate)
  dG_obs  = dlog GCEC1                       (real government consumption and investment)
  -> each demeaned over 1995Q1-2019Q4
  dby_obs = d(FYGFGDQ188S/100) minus the 1995-2019 mean of the same quarter of the year
            (debt held by the public / GDP is not seasonally adjusted; it falls every Q2)
  cyg_obs = one-sided HP gap (lambda = 400,000) of log(HHMSDODNS/GDP), recursion starting in 1966Q1
  qhg_obs = one-sided HP gap (lambda = 400,000) of log(CSUSHPISA/GDPDEF), recursion from 1987Q1
            (not demeaned; level gaps with measurement error in the model)
The one-sided filter is the last point of a two-sided HP filter run on data up to each quarter (BIS method).
The "no crisis" file sets 2008Q3-2012Q4 to missing.
"""
import os
import numpy as np, pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

RAW = "../data/fred_us/fred_us_quarterly_full.csv"
if not os.path.exists(RAW):
    raise SystemExit(f"{RAW} not found: run ../data/fred_us/get_fred_us.py (needs internet access to FRED).")
R = pd.read_csv(RAW, parse_dates=["date"]).set_index("date")
R.index = R.index.to_period("Q")
S = slice("1995Q1", "2019Q4")


def dm(s):
    return s[S] - s[S].mean()


def hp_onesided(x, lam=400000):
    x = x.dropna()[:"2019Q4"]
    v = [np.nan, np.nan] + [hpfilter(x.iloc[: i + 1].values, lamb=lam)[0][-1] for i in range(2, len(x))]
    return pd.Series(v, index=x.index)


B = pd.DataFrame(index=pd.period_range("1995Q1", "2019Q4", freq="Q"))
B["dy_obs"] = dm(np.log(R.GDPC1).diff())
B["dc_obs"] = dm(np.log(R.PCECC96).diff())
B["pi_obs"] = dm(np.log(R.GDPDEF).diff())
B["r_obs"] = dm(np.log(1 + R.FEDFUNDS / 400))
B["cyg_obs"] = hp_onesided(np.log(R.HHMSDODNS / R.GDP)["1966Q1":])[S]
B["qhg_obs"] = hp_onesided(np.log(R.CSUSHPISA / R.GDPDEF)["1987Q1":])[S]
d = (R.FYGFGDQ188S / 100).diff()[S]
B["dby_obs"] = d - d.groupby(d.index.quarter).transform("mean")
B["dG_obs"] = dm(np.log(R.GCEC1).diff())

out = B.copy()
out.insert(0, "data", B.index.to_timestamp().strftime("%Y-%m-%d"))
out.to_csv("Base_FT4_sa_rebuilt.csv", index=False)
nc = out.copy()
nc.loc[(B.index >= pd.Period("2008Q3")) & (B.index <= pd.Period("2012Q4")), list(B.columns)] = np.nan
nc.to_csv("Base_FT4_semcrise_sa_rebuilt.csv", index=False)
try:
    import scipy.io as sio
    sio.savemat("Base_FT4_sa_rebuilt.mat", {c: B[c].values.reshape(-1, 1) for c in B.columns})
    sio.savemat("Base_FT4_semcrise_sa_rebuilt.mat", {c: nc[c].values.reshape(-1, 1).astype(float) for c in B.columns})
except ImportError:
    pass

if os.path.exists("Base_FT4_sa.csv"):
    P = pd.read_csv("Base_FT4_sa.csv")
    print("max |rebuilt - paper| by observable (paper s.d. in brackets):")
    for c in B.columns:
        print(f"  {c:8s} {np.nanmax(np.abs(B[c].values - P[c].values)):.2e}   [{P[c].std():.4f}]")
