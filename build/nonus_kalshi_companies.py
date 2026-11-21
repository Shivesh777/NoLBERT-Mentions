"""List the non-US Kalshi firms. With --scope us the WRDS download has no text for their calls; this writes their
Capital IQ companyids for a second download pass. Run inside work/ after 02_match_calls.py:
    python ../NoLBERT-Mentions/build/nonus_kalshi_companies.py
Writes _work/kalshi_extra_companyids.txt for 1_download_ciq_transcripts.py --extra-companies. Prints counts only.
"""
import os
import pandas as pd

m = pd.read_csv("feasibility/out/matches.csv")
x = m[~m.is_us.astype(bool)]
ids = sorted(set(x.companyid.astype(int)))
os.makedirs("_work", exist_ok=True)
open("_work/kalshi_extra_companyids.txt", "w").write("\n".join(map(str, ids)) + "\n")
print(f"{len(ids)} non-US Kalshi firms, {len(x)} matched Kalshi calls, {int(x.n_contracts.sum())} contracts -> _work/kalshi_extra_companyids.txt")
