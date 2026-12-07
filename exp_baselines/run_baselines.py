"""Baseline experiments for the journal extension of the INFUS 2025 paper (OULAD).

Uses the unmodified copy of oulad_pipeline.py in this folder for loading,
splitting, recommenders and metrics. Only the frequent-itemset step of
mine_rules() is swapped for mlxtend's apriori (same library, same thresholds):
it returns exactly the same itemsets/supports as mlxtend's fpgrowth (checked in
check_miner_equivalence.py) but is 30-70x faster here. Rule generation and
filtering (association_rules + lift + single consequent) are identical to
oulad_pipeline.mine_rules.

Usage:  python run_baselines.py [--workers 2] [--only AAA_2013J ...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oulad_pipeline as op  # noqa: E402

warnings.filterwarnings("ignore")
CACHE = os.path.join(HERE, "cache")
RAW = "./OULAD"
OUT = os.path.join(HERE, "results")

PRESENTATIONS = ["AAA_2013J", "AAA_2014J", "BBB_2013B", "BBB_2013J", "BBB_2014B", "BBB_2014J",
                 "CCC_2014B", "CCC_2014J", "DDD_2013B", "DDD_2013J", "DDD_2014B", "DDD_2014J",
                 "EEE_2013J", "EEE_2014B", "EEE_2014J", "FFF_2013B", "FFF_2013J", "FFF_2014B",
                 "FFF_2014J", "GGG_2013J", "GGG_2014B", "GGG_2014J"]
CUTOFFS = [30, 60, 90]
KS = [5, 10]
SEED, TEST_FRAC, MIN_ITEM = 42, 0.2, 5
CONF_THR = dict(min_support=0.05, min_confidence=0.7, min_lift=1.2)
MAIN_MAX_LEN = 2
MAXLEN3_PRES = ["AAA_2013J", "AAA_2014J", "GGG_2013J", "GGG_2014J", "GGG_2014B"]
SENS_PRES = ["AAA_2013J", "BBB_2014J", "DDD_2013J", "FFF_2014J"]
SENS_SUP = [0.02, 0.05, 0.1, 0.2]
SENS_CONF = [0.5, 0.7, 0.9]


def mine_rules_fast(split, min_support, min_confidence, min_lift, max_len):
    """Same as oulad_pipeline.mine_rules, with apriori instead of fpgrowth."""
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    tx = list(split.train.values())
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
    t = time.time()
    freq = apriori(X, min_support=min_support, use_colnames=True, max_len=max_len, low_memory=True)
    if freq.empty:
        rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    else:
        rules = association_rules(freq, metric="confidence", min_threshold=min_confidence,
                                  num_itemsets=len(X))
        rules = rules[(rules.lift >= min_lift) & (rules.consequents.apply(len) == 1)]
        rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].reset_index(drop=True)
    return rules, time.time() - t, len(freq)


def per_user_rows(pres, cutoff, k, method, recs, split, level="site"):
    pu = op.per_user_metrics(recs, split.test_truth, k).reset_index()
    pu.columns = ["sid", "P", "R", "NDCG", "Hit", "has_rec"]
    pu.insert(0, "method", method)
    pu.insert(0, "K", k)
    pu.insert(0, "cutoff", cutoff)
    pu.insert(0, "presentation", pres)
    pu.insert(1, "level", level)
    return pu


def summary_row(pres, cutoff, k, method, recs, split, pu, n_rules, mine_s, level="site",
                max_len=None, n_train_mining=None, n_itemsets=None, extra=None):
    recommended = {i for lst in recs.values() for i in lst[:k]}
    r = dict(presentation=pres, level=level, cutoff=cutoff, K=k, method=method,
             P=pu.P.mean(), R=pu.R.mean(), NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(),
             user_coverage=pu.has_rec.mean(),
             catalog_coverage=len(recommended) / len(split.item_universe),
             n_rules=n_rules, n_itemsets=n_itemsets, mining_seconds=mine_s, max_len=max_len,
             n_train=n_train_mining, n_test=len(split.test_input), n_items=len(split.item_universe))
    if extra:
        r.update(extra)
    return r


def dataset_stats(pres, df):
    info = pd.read_csv(f"{RAW}/studentInfo.csv")
    m, p = pres.split("_")
    reg = info[(info.code_module == m) & (info.code_presentation == p)]
    counts = df.groupby("site").sid.nunique()
    dff = df[df.site.isin(counts[counts >= MIN_ITEM].index)]
    svle_rows = sum(1 for _ in open(f"{CACHE}/{pres}/studentVle.csv")) - 1
    fr = dff.drop_duplicates("sid").final_result.value_counts()
    n = dff.sid.nunique()
    row = dict(presentation=pres, registered_students=len(reg), students_with_vle=df.sid.nunique(),
               students_after_filter=n, resources_raw=df.site.nunique(),
               resources_after_filter=dff.site.nunique(),
               activity_types=dff.activity_type.nunique(),
               vle_click_rows=svle_rows, student_resource_pairs=len(dff),
               mean_resources_per_student=len(dff) / max(n, 1))
    for res in ["Pass", "Distinction", "Fail", "Withdrawn"]:
        row[f"n_{res}"] = int(fr.get(res, 0))
        row[f"pct_{res}"] = fr.get(res, 0) / n
    return row


def run_presentation(pres):
    t0 = time.time()
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    stats = dataset_stats(pres, df)
    summ, pus, log = [], [], []

    # --- main grid: site level ---------------------------------------------
    split_all = {c: op.build_split(df, "site", c, TEST_FRAC, "all", MIN_ITEM, SEED) for c in CUTOFFS}
    split_suc = {c: op.build_split(df, "site", c, TEST_FRAC, "success", MIN_ITEM, SEED) for c in CUTOFFS}
    for c in CUTOFFS:  # sanity: same test students / truth across outcome filters
        assert split_all[c].test_input == split_suc[c].test_input
        assert split_all[c].test_truth == split_suc[c].test_truth
        stats[f"test_students_c{c}"] = len(split_all[c].test_input)
        stats[f"mean_truth_items_c{c}"] = np.mean([len(v) for v in split_all[c].test_truth.values()])
        stats[f"mean_input_items_c{c}"] = np.mean([len(v) for v in split_all[c].test_input.values()])
    stats["train_students_all"] = len(split_all[60].train)
    stats["train_students_success"] = len(split_suc[60].train)

    # Rules do not depend on the cutoff (train students' full histories): mine once.
    rules_all, t_all, nf_all = mine_rules_fast(split_all[60], max_len=MAIN_MAX_LEN, **CONF_THR)
    rules_suc, t_suc, nf_suc = mine_rules_fast(split_suc[60], max_len=MAIN_MAX_LEN, **CONF_THR)
    log.append(f"{pres}: rules_all={len(rules_all)} ({t_all:.1f}s) rules_success={len(rules_suc)} ({t_suc:.1f}s)")
    os.makedirs(f"{OUT}/rules", exist_ok=True)
    for name, r in (("all", rules_all), ("success", rules_suc)):
        r.assign(antecedents=r.antecedents.apply(sorted), consequents=r.consequents.apply(sorted)) \
         .to_csv(f"{OUT}/rules/{pres}_site_{name}_maxlen{MAIN_MAX_LEN}.csv.gz", index=False)

    for c in CUTOFFS:
        sa, ss = split_all[c], split_suc[c]
        for k in KS:
            runs = {
                "popularity": (op.rec_popularity(sa, k), sa, None, None, None, len(sa.train)),
                "item_knn": (op.rec_itemknn(sa, k), sa, None, None, None, len(sa.train)),
                "plain_arm_all": (op.rec_arm(sa, k, rules_all), sa, len(rules_all), t_all, nf_all, len(sa.train)),
                "plain_arm_success": (op.rec_arm(ss, k, rules_suc), ss, len(rules_suc), t_suc, nf_suc, len(ss.train)),
            }
            for m, (recs, sp, nr, ms, nf, ntr) in runs.items():
                pu = per_user_rows(pres, c, k, m, recs, sp)
                pus.append(pu)
                summ.append(summary_row(pres, c, k, m, recs, sp, pu, nr, ms,
                                        max_len=MAIN_MAX_LEN if nr is not None else None,
                                        n_train_mining=ntr, n_itemsets=nf))

    # --- max_len 3 side experiment (cutoff 60, both K) ---------------------
    if pres in MAXLEN3_PRES:
        for filt, sp in (("all", split_all[60]), ("success", split_suc[60])):
            r3, t3, nf3 = mine_rules_fast(sp, max_len=3, **CONF_THR)
            log.append(f"{pres}: max_len3 {filt} rules={len(r3)} ({t3:.1f}s)")
            for k in KS:
                recs = op.rec_arm(sp, k, r3)
                m = f"plain_arm_{filt}_maxlen3"
                pu = per_user_rows(pres, 60, k, m, recs, sp)
                pus.append(pu)
                summ.append(summary_row(pres, 60, k, m, recs, sp, pu, len(r3), t3, max_len=3,
                                        n_train_mining=len(sp.train), n_itemsets=nf3))

    # --- conference setting: activity-type level, cutoff 60 ----------------
    sa = op.build_split(df, "activity_type", 60, TEST_FRAC, "all", MIN_ITEM, SEED)
    ra, ta, nfa = mine_rules_fast(sa, max_len=MAIN_MAX_LEN, **CONF_THR)
    stats["activity_type_items"] = len(sa.item_universe)
    stats["activity_type_test_students_c60"] = len(sa.test_input)
    for k in KS:
        for m, recs, nr, ms, nf in (("plain_arm_all", op.rec_arm(sa, k, ra), len(ra), ta, nfa),
                                    ("popularity", op.rec_popularity(sa, k), None, None, None)):
            pu = per_user_rows(pres, 60, k, m, recs, sa, level="activity_type")
            pus.append(pu)
            summ.append(summary_row(pres, 60, k, m, recs, sa, pu, nr, ms, level="activity_type",
                                    max_len=MAIN_MAX_LEN if nr is not None else None,
                                    n_train_mining=len(sa.train), n_itemsets=nf))

    # --- threshold sensitivity (site, cutoff 60, K=10, all students) -------
    sens = []
    if pres in SENS_PRES:
        sp = split_all[60]
        for sup in SENS_SUP:
            for conf in SENS_CONF:
                r, ts, nf = mine_rules_fast(sp, sup, conf, 1.2, MAIN_MAX_LEN)
                recs = op.rec_arm(sp, 10, r)
                pu = op.per_user_metrics(recs, sp.test_truth, 10)
                rec_items = {i for lst in recs.values() for i in lst}
                sens.append(dict(presentation=pres, min_support=sup, min_confidence=conf, min_lift=1.2,
                                 max_len=MAIN_MAX_LEN, n_itemsets=nf, n_rules=len(r), mining_seconds=ts,
                                 P=pu["P@10"].mean(), R=pu["R@10"].mean(), NDCG=pu["NDCG@10"].mean(),
                                 Hit=pu["Hit@10"].mean(), user_coverage=pu.has_rec.mean(),
                                 catalog_coverage=len(rec_items) / len(sp.item_universe),
                                 n_train=len(sp.train), n_test=len(sp.test_input),
                                 n_items=len(sp.item_universe)))

    log.append(f"{pres}: done in {time.time() - t0:.1f}s")
    print("\n".join(log), flush=True)
    return dict(pres=pres, summary=summ, per_user=pd.concat(pus, ignore_index=True), stats=stats,
                sens=sens, seconds=time.time() - t0, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    pres = args.only or PRESENTATIONS
    # Biggest presentations first for better load balancing.
    size = {p: os.path.getsize(f"{CACHE}/{p}/studentVle.csv") for p in pres}
    pres = sorted(pres, key=size.get, reverse=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(args.workers, maxtasksperchild=1) as pool:
        res = pool.map(run_presentation, pres, chunksize=1)
    res = sorted(res, key=lambda r: PRESENTATIONS.index(r["pres"]))
    pd.DataFrame([r for x in res for r in x["summary"]]).to_csv(f"{HERE}/summary.csv", index=False)
    pd.concat([x["per_user"] for x in res], ignore_index=True).to_csv(f"{HERE}/per_user.csv.gz", index=False)
    pd.DataFrame([x["stats"] for x in res]).to_csv(f"{HERE}/dataset_stats.csv", index=False)
    pd.DataFrame([r for x in res for r in x["sens"]]).to_csv(f"{HERE}/sensitivity.csv", index=False)
    with open(f"{HERE}/run_log.txt", "w") as f:
        for x in res:
            f.write("\n".join(x["log"]) + "\n")
        f.write(f"TOTAL wall time {time.time() - t0:.1f}s with {args.workers} workers\n")
    print(f"TOTAL wall time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
