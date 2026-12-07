"""Step 3: within-presentation prospective-information check.
Same split as the paper (build_split site level, test_frac 0.2, min_item_students 5, seed 42).
Training information:
  paper      : train students' FULL histories (whole presentation); success methods use final results
  trunc_all  : train students' items first used <= cutoff d only, NO outcome filter (what is
               actually available at day d of a running presentation)
  trunc_succ : truncated at d but success-filtered (decomposition only; labels not available)
  full_all   : full histories, no outcome filter (decomposition only)
Test students, inputs and ground truth are identical in all variants.
Additionally (Step 2 reference) every method is re-run with items restricted to the
fingerprint-aligned set when the presentation is the test side of a chronological pair."""
import time, numpy as np, pandas as pd
from common import *
from run_eval_presets import PRES

SEED = 42
rows, pus = [], []
t0 = time.time()
for pres in PRES:
    df = load(pres)
    types, week = site_types(pres)
    for d in (30, 60, 90):
        sp = op.build_split(df, "site", d, 0.2, "all", 5, SEED)
        uni = sp.item_universe
        dd = df[df.site.isin(uni) & df.sid.isin(sp.train)]
        res = dd.drop_duplicates("sid").set_index("sid").final_result
        full_all = sp.train
        trunc_all = {s: set(g.site) for s, g in dd[dd.first_day <= d].groupby("sid")}
        succ = lambda t: {s: x for s, x in t.items() if res[s] in op.SUCCESS}
        variants = {"paper": (full_all, succ(full_all)), "trunc_all": (trunc_all, trunc_all),
                    "trunc_succ": (trunc_all, succ(trunc_all)), "full_all": (full_all, full_all)}
        for v, (tr_a, tr_s) in variants.items():
            # tr_a feeds the "all students" methods, tr_s the "success" methods
            meth = {"popularity_all": pop_recs(tr_a, sp.test_input),
                    "plain_arm_all_lift1.2": arm_recs(semrec.mine_pairs(tr_a, SUP, CONF, 1.2), sp.test_input),
                    "item_knn_all": knn_recs(tr_a, sp.test_input, uni),
                    "plain_arm_success_nolift": arm_recs(semrec.mine_pairs(tr_s, SUP, CONF, 0.0), sp.test_input),
                    "semantic_success_nolift": sem_recs(tr_s, sp.test_input, types, week, d)}
            if v in ("trunc_succ", "full_all"):      # decomposition: only the outcome-dependent methods
                meth = {k: x for k, x in meth.items() if "success" in k}
            if v == "trunc_all":
                pass
            for name, r in meth.items():
                pu = metrics(r, sp.test_truth)
                pus.append(pu.reset_index().assign(presentation=pres, cutoff=d, method=name, variant=v))
                rec_items = {i for l in r.values() for i in l}
                rows.append(dict(presentation=pres, cutoff=d, method=name, variant=v,
                                 P=pu.P.mean(), R=pu.R.mean(), NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(),
                                 user_coverage=pu.has_rec.mean(), catalog_coverage=len(rec_items) / len(uni),
                                 n_test=len(pu), n_train=len(tr_s if "success" in name else tr_a),
                                 truth_items_seen_in_train=np.mean([len(t & set().union(*(tr_s if "success" in name else tr_a).values())) / len(t)
                                                                    for t in sp.test_truth.values()])))
    print(pres, f"{time.time() - t0:.0f}s", flush=True)

S = pd.DataFrame(rows)
S.to_csv("./exp_chrono/step3_per_presentation.csv", index=False)
pd.concat(pus).to_csv("./exp_chrono/step3_per_user.csv.gz", index=False)
agg = S.groupby(["cutoff", "method", "variant"])[["P", "R", "NDCG", "Hit", "user_coverage", "catalog_coverage", "truth_items_seen_in_train"]].mean().reset_index()
agg.to_csv("./exp_chrono/step3_summary.csv", index=False)
print(agg.round(3).to_string())
