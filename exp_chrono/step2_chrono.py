"""Step 2: strictly chronological evaluation (train on a completed earlier presentation,
test on ALL students of a later presentation), on fingerprint-aligned resources only."""
import time, numpy as np, pandas as pd
from common import *

MAP = pd.read_csv("./exp_chrono/alignment_map_fingerprint.csv")
PAIRS = MAP[["module", "train", "test"]].drop_duplicates().itertuples(index=False)
KIND = pd.read_csv("./exp_chrono/alignment_quality_fingerprint.csv").set_index(["module", "train", "test"]).kind
CUTOFFS = [30, 60, 90]
SEED = 42


def items_filtered(df):
    cnt = df.groupby("site").sid.nunique()
    return df[df.site.isin(cnt[cnt >= 5].index)]


rows, pus = [], []
t0 = time.time()
for m, pa, pb in PAIRS:
    mp = MAP[(MAP.module == m) & (MAP.train == pa) & (MAP.test == pb)]
    mp = dict(zip(mp.site_train, mp.site_test))
    aligned = set(mp.values())
    # ---- train: completed earlier presentation, ALL its students, full histories, mapped ids
    A = items_filtered(load(f"{m}_{pa}"))
    A = A[A.site.isin(mp)].assign(site=lambda d: d.site.map(mp))
    tr_all = {s: set(g.site) for s, g in A.groupby("sid")}
    res = A.drop_duplicates("sid").set_index("sid").final_result
    tr_suc = {s: t for s, t in tr_all.items() if res[s] in op.SUCCESS}
    rules_all = semrec.mine_pairs(tr_all, SUP, CONF, 1.2)
    rules_suc = semrec.mine_pairs(tr_suc, SUP, CONF, 0.0)
    types, week = site_types(f"{m}_{pb}")
    # ---- test: later presentation, ALL students
    B = items_filtered(load(f"{m}_{pb}"))
    # paper's 20% test students in the later presentation (for a matched comparison)
    paper_test = set(op.build_split(B, "site", 60, 0.2, "all", 5, SEED).test_input) | \
        set(op.build_split(B, "site", 30, 0.2, "all", 5, SEED).test_input) | set(op.build_split(B, "site", 90, 0.2, "all", 5, SEED).test_input)
    for d in CUTOFFS:
        inp, tru, full_truth_n, full_truth_al = {}, {}, 0, 0
        for s, g in B.groupby("sid"):
            f = g.groupby("site").first_day.min()
            before, after = set(f[f <= d].index), set(f[f > d].index)
            if before and after:
                full_truth_n += len(after); full_truth_al += len(after & aligned)
            bi, ai = before & aligned, (after & aligned) - before
            if bi and ai:
                inp[s], tru[s] = bi, ai
        meth = {"popularity_prior_all": pop_recs(tr_all, inp),
                "popularity_prior_success": pop_recs(tr_suc, inp),
                "plain_arm_prior_all_lift1.2": arm_recs(rules_all, inp),
                "plain_arm_prior_success_nolift": arm_recs(rules_suc, inp),
                "item_knn_prior_success": knn_recs(tr_suc, inp, aligned),
                "semantic_prior_success_nolift": sem_recs(tr_suc, inp, types, week, d)}
        for name, r in meth.items():
            pu = metrics(r, tru)
            pu["paper_test"] = pu.index.isin(paper_test)
            pus.append(pu.reset_index().assign(module=m, train=pa, test=pb, cutoff=d, method=name))
            for subset, q in (("all_students", pu), ("paper_test_students", pu[pu.paper_test])):
                rows.append(dict(module=m, train=pa, test=pb, kind=KIND[(m, pa, pb)], cutoff=d, method=name,
                                 eval_students=subset, P=q.P.mean(), R=q.R.mean(), NDCG=q.NDCG.mean(),
                                 Hit=q.Hit.mean(), user_coverage=q.has_rec.mean(), n_test=len(q),
                                 n_aligned_items=len(aligned), n_rules=len(rules_all) if "all_lift" in name else len(rules_suc),
                                 n_train=len(tr_all) if name.endswith("_all") or "all_lift" in name else len(tr_suc),
                                 share_truth_alignable=full_truth_al / max(full_truth_n, 1)))
    print(m, pa, pb, f"{time.time() - t0:.0f}s", flush=True)

S = pd.DataFrame(rows)
S.to_csv("./exp_chrono/step2_chrono_per_pair.csv", index=False)
pd.concat(pus).to_csv("./exp_chrono/step2_chrono_per_user.csv.gz", index=False)
agg = S.groupby(["kind", "eval_students", "cutoff", "method"])[["P", "R", "NDCG", "Hit", "user_coverage", "n_test", "share_truth_alignable"]].mean().reset_index()
agg.to_csv("./exp_chrono/step2_chrono_summary.csv", index=False)
print(agg[agg.eval_students == "all_students"].round(3).to_string())
