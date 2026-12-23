"""omega_mp: Treasury (fiscal authority) weight in macroprudential governance, country-year, 2005-2023.

Coding rule (two components, each in {0, 0.5, 1}):
  A (decision-maker): who decides the main bank-based macroprudential instruments
     (countercyclical capital buffer, LTV/DSTI limits, mortgage-insurance rules, sectoral risk weights).
     1   = ministry/government (minister, council of ministers, government decree, agency that is part of government)
     0.5 = agency without legal independence from the executive, or decision shared with the government
     0   = central bank or legally independent agency
  B (committee): existence and leadership of a financial-stability committee/council
     1   = exists and is chaired (or co-chaired) by the finance ministry/government
     0.5 = exists and the finance ministry is a voting member but does not chair
     0   = does not exist, or the finance ministry is absent or only an observer
  omega_mp = (A + B) / 2

Each country has a list of periods (start_year, A, B); a value holds from start_year until the next change.
conf: "high"   = verified in a primary or official source;
      "medium" = coded from secondary knowledge, not verified in a primary source (ARG, KOR, RUS, SAU, THA).
"ECB OP 400" = ECB Occasional Paper No. 400 (macroprudential authorities in the EU), tables cited in the notes.
Output: omega_mp.csv (iso3, year, A_decisor, B_comite, omega_mp, conf, source)
"""
import pandas as pd

C = {
 # iso3: (periods, confidence, source / note)
 "ARG": ([(2005, 0, 0)], "medium", "BCRA decides; no formal committee. 2012 reform of the BCRA charter (de facto influence) not coded."),
 "AUS": ([(2005, 0, 0.5)], "high", "APRA (independent) decides; Council of Financial Regulators chaired by the RBA governor, Treasury a member since 2003, no decision power (RBA; cfr.gov.au)."),
 "AUT": ([(2005, 0, 0), (2014, 0, 1)], "high", "Financial Market Stability Board (FMSG) since 2014, chaired by the Ministry of Finance (ECB OP 400, tab. 3.5); FMA decides."),
 "BEL": ([(2005, 0, 0)], "high", "NBB/CBFA; NBB is the single authority (ECB OP 400)."),
 "BRA": ([(2005, 0.5, 1)], "high", "National Monetary Council (CMN) chaired by the Finance Minister, with the Planning Minister and the BCB governor (Law 9,069/1995); BCB implements measures."),
 "CAN": ([(2005, 1, 1)], "high", "Minister of Finance sets mortgage-insurance rules (IMF 2020; Canada Gazette); Senior Advisory Committee chaired by the Deputy Minister of Finance."),
 "CHE": ([(2005, 0, 0), (2012, 1, 0)], "high", "Federal Council activates the CCyB on a proposal by the SNB since 2012 (admin.ch)."),
 "CHL": ([(2005, 0.5, 0), (2011, 0.5, 1)], "high", "Financial Stability Council (CEF) created in 2011, chaired by the Finance Minister (DS 953/2011; Law 20,789); SBIF/CMF heads appointed by the President."),
 "CHN": ([(2005, 1, 0), (2017, 1, 1)], "high", "PBoC and CBRC under the State Council; Financial Stability and Development Committee created Jul-2017, chaired by a vice-premier (Ma Kai, then Liu He); dissolved in 2023."),
 "COL": ([(2005, 1, 1)], "high", "Financial System Coordination Committee (CCSSF) chaired by the Finance Minister (Decree 2555/2010, art. 11.1.1.1.1); the Ministry regulates by decree (URF)."),
 "CZE": ([(2005, 0, 0)], "high", "CNB is the single authority (ECB OP 400)."),
 "DEU": ([(2005, 0.5, 0), (2013, 0.5, 1)], "high", "Financial Stability Committee (AFS) since 2013 chaired by the Ministry of Finance (ECB OP 400); BaFin under legal supervision of the Ministry of Finance."),
 "DNK": ([(2005, 0.5, 0), (2013, 1, 0)], "high", "Government sets the CCyB (ECB OP 400, tab. 3.4); Systemic Risk Council (2013) chaired by the central bank, ministries without vote."),
 "ESP": ([(2005, 0, 0), (2019, 0, 1)], "high", "AMCESFI (2019) chaired by the Ministry of Economy (ECB OP 400); Banco de Espana decides."),
 "FIN": ([(2005, 0, 0), (2014, 0.5, 0)], "high", "FIN-FSA board decides since 2014 (Credit Institutions Act); the Ministry of Finance appoints one of five board members (IMF CR 17/5; FIN-FSA). No committee."),
 "FRA": ([(2005, 0, 0), (2010, 0, 1), (2013, 1, 1)], "high", "CRFS (2010) and HCSF (2013) chaired by the Minister (ECB OP 400); HCSF decides the CCyB and borrower-based measures."),
 "GBR": ([(2005, 0.5, 1), (2013, 0, 0)], "high", "Tripartite Standing Committee on Financial Stability chaired by HM Treasury, MoU of 1997/2006 (BoE); BoE Financial Policy Committee since 2013, Treasury non-voting."),
 "GRC": ([(2005, 0, 0)], "high", "Bank of Greece is the single authority, no committee (ECB OP 400). The 2008 Supervisory Council chaired by the Minister dealt with liquidity support, not macroprudential policy."),
 "HKG": ([(2005, 0.5, 1)], "high", "Monetary Authority appointed by the Financial Secretary; the FS is responsible for financial stability and chairs the Banking Advisory Committee (HKMA; Exchange Fund Ordinance); HKMA sets LTV limits."),
 "HUN": ([(2005, 0.5, 0), (2010, 1, 0.5), (2014, 0, 0)], "high", "LTV set by Government Decree 361/2009; tripartite Financial Stability Board (MNB, Ministry of Finance, PSZAF) from Jan-2010, chair not specified (MNB); MNB macroprudential authority since Oct-2013 (Act CXXXIX/2013)."),
 "IDN": ([(2005, 0, 1)], "high", "BI decides LTV; Financial System Stability Forum (FKSSK) created Dec-2005 by joint decree of MoF, BI and LPS; KSSK (2013, Law 9/2016) chaired by the Minister of Finance (BIS Papers 94; OJK)."),
 "IND": ([(2005, 0, 0.5), (2011, 0, 1)], "high", "RBI decides; FSDC (Dec-2010) chaired by the Finance Minister; before, HLCCFM chaired by the RBI governor with the Finance Secretary as member (RBI; Lok Sabha)."),
 "IRL": ([(2005, 0, 0), (2007, 0, 0.5), (2011, 0, 0)], "high", "Domestic Standing Group created Jul-2007 by MoU between the Central Bank, the Regulator and the Department of Finance (Oireachtas Banking Inquiry); Finance had no legal role over the Regulator; CBI single authority after the 2010 reform."),
 "ISR": ([(2005, 0, 0), (2019, 0, 0.5)], "high", "Supervisor of Banks (BoI) sets LTV (2012); Financial Stability Committee created by law in Nov-2018, chaired by the BoI governor, with the Ministry of Finance Director General as deputy (BoI)."),
 "ITA": ([(2005, 0, 0), (2008, 0, 1)], "high", "Committee for the safeguard of financial stability, protocol of 7-Mar-2008, chaired by the Minister of Economy; the BdI-chaired macroprudential committee was only created by D.lgs. 207/2023."),
 "JPN": ([(2005, 1, 0), (2014, 1, 0.5)], "high", "FSA (a government body) sets the CCyB; FSA-BoJ Council for Cooperation on Financial Stability since Jun-2014, not chaired by the Ministry of Finance (FSB peer review 2016; BoJ)."),
 "KOR": ([(2005, 1, 0), (2012, 1, 1)], "medium", "Financial Services Commission (government) sets LTV/DTI; macro-financial meeting chaired by the Vice Minister of Finance (start date to be verified)."),
 "LUX": ([(2005, 0.5, 0), (2015, 0.5, 1)], "high", "Systemic Risk Committee (CdRS, 2015) chaired by the Ministry of Finance, unanimity rule (ECB OP 400); CSSF decides."),
 "MEX": ([(2005, 0.5, 0), (2010, 0.5, 1)], "high", "Financial System Stability Council (CESF) installed Aug-2010, chaired by the Secretary of Finance (Banxico); CNBV is a body of the SHCP."),
 "MYS": ([(2005, 0, 0), (2010, 0, 0.5)], "high", "BNM decides; Financial Stability Executive Committee (2010, Central Bank Act 2009) chaired by the governor, with the Treasury Secretary-General as member (BNM)."),
 "NLD": ([(2005, 0, 0), (2012, 0, 0.5)], "high", "Financial Stability Committee (2012) chaired by DNB (ECB OP 400), Ministry of Finance a member."),
 "NOR": ([(2005, 0.5, 0), (2013, 1, 0), (2022, 0.5, 0)], "high", "Ministry of Finance set the CCyB 2013-2021; delegated to Norges Bank in Sep-2021; the Ministry keeps the systemic risk buffer and mortgage regulations."),
 "NZL": ([(2005, 0, 0)], "high", "RBNZ decides; May-2013 MoU requires prior consultation with the Minister, but the final decision is the RBNZ's (RBNZ; NZ Treasury). No committee: B = 0 under the rule."),
 "POL": ([(2005, 0.5, 0), (2008, 0.5, 1), (2016, 1, 0.5)], "high", "Financial Stability Committee (KSF, 2008) chaired by the Ministry of Finance; since Nov-2015 the macroprudential KSF is chaired by the NBP, Finance a member (NBP; ECB CON/2008/39). The Ministry sets buffers by regulation."),
 "PRT": ([(2005, 0, 0)], "high", "Banco de Portugal is the single authority (ECB OP 400)."),
 "RUS": ([(2005, 0, 0)], "medium", "CBR decides; mega-regulator since 2013."),
 "SAU": ([(2005, 0.5, 0)], "medium", "SAMA under government control; no committee."),
 "SGP": ([(2005, 1, 0)], "high", "MAS board chaired by a cabinet minister; property cooling measures announced jointly by MoF, MND and MAS (MAS; IMF 2019)."),
 "SWE": ([(2005, 0.5, 0), (2014, 0.5, 1)], "high", "Financial Stability Council created Dec-2013 (first meeting Feb-2014), chaired by the Minister for Financial Markets, no decision power; FI (a government agency) is the macroprudential authority (IMF CR 17/311; government.se)."),
 "THA": ([(2005, 0, 0)], "medium", "BoT decides."),
 "TUR": ([(2005, 0.5, 0), (2011, 0.5, 1)], "high", "Financial Stability Committee (Jul-2011) chaired by the deputy prime minister/minister (IMF 2017; TEPAV); BDDK board appointed by the Council of Ministers."),
 "USA": ([(2005, 0.5, 1)], "high", "President's Working Group on Financial Markets (EO 12631, 1988) chaired by the Treasury Secretary; FSOC since 2010, also chaired by the Treasury; OCC is part of the Treasury."),
 "ZAF": ([(2005, 0, 0), (2018, 0, 0.5)], "high", "SARB decides; Financial Stability Oversight Committee (FSR Act 2017) chaired by the SARB governor, with the Treasury Director-General as member (FSR Act s.22-24; IMF 2022)."),
}

rows = []
for iso, (per, conf, note) in C.items():
    per = sorted(per)
    for y in range(2005, 2024):
        a, b = next((pa, pb) for (y0, pa, pb) in reversed(per) if y >= y0)
        rows.append(dict(iso3=iso, year=y, A_decisor=a, B_comite=b, omega_mp=(a + b) / 2, conf=conf, source=note))
om = pd.DataFrame(rows)
om.to_csv("omega_mp.csv", index=False)
if __name__ == "__main__":
    print(om.groupby("iso3").omega_mp.agg(["min", "max", "nunique"]).query("nunique>1"))
    print("countries:", om.iso3.nunique(), " with changes:", (om.groupby("iso3").omega_mp.nunique() > 1).sum(),
          " high confidence:", (om.drop_duplicates("iso3").conf == "high").sum())
    print(om[om.year == 2015].omega_mp.describe().round(2))
