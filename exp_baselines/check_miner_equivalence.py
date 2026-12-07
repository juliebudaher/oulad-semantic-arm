"""Check that mlxtend apriori and fpgrowth return identical frequent itemsets
(and the original oulad_pipeline.mine_rules identical rules) on a few settings."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oulad_pipeline as op
from run_baselines import mine_rules_fast, CACHE

for pres, filt, ml in [("AAA_2013J", "all", 2), ("AAA_2013J", "success", 3), ("GGG_2014J", "all", 3),
                       ("EEE_2014B", "all", 2)]:
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    sp = op.build_split(df, "site", 60, outcome_filter=filt)
    t = time.time(); ref = op.mine_rules(sp, 0.05, 0.7, 1.2, ml); tr = time.time() - t
    new, tn, _ = mine_rules_fast(sp, 0.05, 0.7, 1.2, ml)
    key = lambda r: {(a, c): (round(s, 10), round(cf, 10), round(l, 10))
                     for a, c, s, cf, l in zip(r.antecedents, r.consequents, r.support, r.confidence, r.lift)}
    print(f"{pres} {filt} max_len={ml}: fpgrowth rules={len(ref)} ({tr:.1f}s) apriori rules={len(new)} "
          f"({tn:.1f}s) identical={key(ref) == key(new)}", flush=True)
