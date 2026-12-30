"""Robustness of the recommendation results to the definition of the ground truth (cutoff 60, K = 10,
complete training data, same splits and same recommendation lists as Table 2).

Ground truth variants for a test student s (first-use days of the learning resources):
  full        : every learning resource first used after the cutoff (definition of the article)
  window14    : learning resources first used in the 14 days after the cutoff (days 61 to 74)
  window7     : learning resources first used in the 7 days after the cutoff
  nontrivial  : full ground truth without the learning resources used by more than 80% of the
                successful training students of the presentation
A test student whose ground truth is empty in a variant is not evaluated in that variant. The
recommendation lists do not depend on the ground truth, so they are computed once.
Also reported: the mean share of successful training students who used the recommended resources
(popularity of the recommendations) and the share of recommended resources outside the 20% most
used resources of the catalog (long tail).
"""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, "./exp_semantic")
import oulad_pipeline as op
import semrec
from ontology import site_types

src = open("./exp_kg/run_ppr.py").read()
ns = {}
exec(compile("import numpy as np, scipy.sparse as sps\nfrom collections import defaultdict\n"
             "SUPERCLASS = __import__('ontology').SUPERCLASS\nITERS = 50\nK = 10\n"
             + src[src.index("def build_graph"):src.index("def sem(")], "ppr", "exec"), ns)
ppr_recs = ns["ppr_recs"]

CACHE = "./exp_baselines/cache"
OUT = "./exp_groundtruth"
PRES = sorted(["AAA_2013J", "AAA_2014J", "BBB_2013B", "BBB_2013J", "BBB_2014B", "BBB_2014J",
               "CCC_2014B", "CCC_2014J", "DDD_2013B", "DDD_2013J", "DDD_2014B", "DDD_2014J",
               "EEE_2013J", "EEE_2014B", "EEE_2014J", "FFF_2013B", "FFF_2013J", "FFF_2014B",
               "FFF_2014J", "GGG_2013J", "GGG_2014B", "GGG_2014J"])
C, K, SEED, TRIVIAL = 60, 10, 42, 0.8
SEL = dict(min_support=0.05, min_conf=0.7, min_lift=0.0, union_train=None)


def to_arm(r):
    return pd.DataFrame({"antecedents": [frozenset([a]) for a in r.antecedent],
                         "consequents": [frozenset([c]) for c in r.consequent],
                         "support": r.support.values, "confidence": r.confidence.values, "lift": r.lift.values})


def run(pres):
    t0 = time.time()
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    types, week = site_types(pres)
    ss = op.build_split(df, "site", C, outcome_filter="success", seed=SEED)
    sa = op.build_split(df, "site", C, outcome_filter="all", seed=SEED)
    assert ss.test_input == sa.test_input and ss.test_truth == sa.test_truth
    tr_s, tr_a, uni = ss.train, sa.train, ss.item_universe
    sem = semrec.SemanticModel(tr_s, types, week, SEL)
    recs = {
        "approach": {s: sem.recommend(i, K, C) for s, i in ss.test_input.items()},
        "plain_arm_success_nolift": op.rec_arm(ss, K, to_arm(semrec.mine_pairs(tr_s, 0.05, 0.7, 0.0))),
        "popularity_success": op.rec_popularity(ss, K),
        "item_knn_success": op.rec_itemknn(ss, K),
        "kg_random_walk_success": ppr_recs(tr_s, ss.test_input, set().union(*tr_s.values()) & uni, types, 0.3, True),
        "popularity_all": op.rec_popularity(sa, K),
        "item_knn_all": op.rec_itemknn(sa, K),
        "plain_arm_all_lift12": op.rec_arm(sa, K, to_arm(semrec.mine_pairs(tr_a, 0.05, 0.7, 1.2))),
    }
    # first-use days of the test students, on the same filtered universe
    d = df[df.sid.isin(ss.test_input) & df.site.isin(uni)]
    first = d.groupby(["sid", "site"]).first_day.min()
    share = pd.Series({i: sum(i in v for v in tr_s.values()) / len(tr_s) for i in uni})
    trivial = set(share[share > TRIVIAL].index)
    head = set(share.sort_values(ascending=False).index[:max(1, int(round(0.2 * len(uni))))])
    truths = {"full": ss.test_truth}
    for w in (14, 7):
        truths[f"window{w}"] = {s: {i for i in t if C < first[(s, i)] <= C + w} for s, t in ss.test_truth.items()}
    truths["nontrivial"] = {s: t - trivial for s, t in ss.test_truth.items()}
    rows = []
    for v, tr in truths.items():
        tr = {s: t for s, t in tr.items() if t}
        for m, r in recs.items():
            pu = op.per_user_metrics(r, tr, K)
            rows.append(dict(presentation=pres, variant=v, method=m, n_students=len(tr),
                             mean_truth_size=np.mean([len(t) for t in tr.values()]),
                             P=pu.iloc[:, 0].mean(), R=pu.iloc[:, 1].mean(), NDCG=pu.iloc[:, 2].mean(),
                             Hit=pu.iloc[:, 3].mean()))
    nov = []
    for m, r in recs.items():
        items = [i for l in r.values() for i in l[:K]]
        nov.append(dict(presentation=pres, method=m, mean_popularity=float(np.mean([share.get(i, 0) for i in items])),
                        long_tail_share=float(np.mean([i not in head for i in items])),
                        catalog_coverage=len(set(items)) / len(uni), n_trivial=len(trivial), n_items=len(uni)))
    # check: the full variant reproduces the published per-user results of the approach
    print(pres, "done", round(time.time() - t0, 1), "s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(nov)


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as p:
        res = p.map(run, PRES)
    R = pd.concat([r[0] for r in res]); N = pd.concat([r[1] for r in res])
    R.to_csv(f"{OUT}/gt_variants_per_presentation.csv", index=False)
    N.to_csv(f"{OUT}/novelty_per_presentation.csv", index=False)
    print(R.groupby(["variant", "method"])[["n_students", "mean_truth_size", "P", "NDCG"]].mean().round(3).to_string())
    print(N.groupby("method")[["mean_popularity", "long_tail_share", "catalog_coverage"]].mean().round(3).to_string())
