"""Fallback baselines (A) and training-only resource filter (B).

A. Fallback baselines in the cutoff-limited setting (training data = train students' items
   first used <= cutoff, no outcome filter), to isolate the effect of the hierarchy from the
   effect of simply completing short lists:
     plain_arm            : plain ARM, support 0.05, confidence 0.7, no lift threshold
     arm_popfill          : plain_arm, list completed with the most popular unused resources
     arm_typefill         : plain_arm, list completed with the most popular unused resources whose
                            activity type occurs in the student's input, then global popularity
     framework            : ontology-enhanced framework (selected setting)
     framework_nohier     : framework without hierarchy/generalized rules
     popularity, item_knn : as in the paper
B. Resource filter fitted on training data only. The paper drops resources used by < 5 students
   of the whole presentation (train + test, full histories). Here the filter counts training
   students only (full histories for the main protocol, histories truncated at the cutoff for the
   cutoff-limited setting), it restricts only the candidate resources, and the test inputs and
   ground truth are NOT filtered.
Test students: same seed (42) and test fraction (0.2) as the paper.
"""
import sys, time
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, "./exp_chrono")
from common import op, semrec, site_types, load, arm_recs, knn_recs, metrics, SUP, CONF, K
from run_eval_presets import PRES

OUT = "./exp_robustness"
SEED = 42


def split_paper(df, d):
    return op.build_split(df, "site", d, 0.2, "all", 5, SEED)


def split_trainfilter(df, d):
    """Same students as the paper split; no filtering of test inputs/ground truth."""
    students = np.array(sorted(df.sid.unique()))
    # the paper shuffles the students remaining after the item filter; the item filter can only
    # remove students whose resources are all rare, so we reuse the paper's student partition
    sp0 = op.build_split(df, "site", d, 0.2, "all", 5, SEED)
    rng = np.random.default_rng(SEED)
    st = np.array(sorted(df[df.site.isin(sp0.item_universe)].sid.unique()))
    rng.shuffle(st)
    n_test = int(len(st) * 0.2)
    test_ids, train_ids = set(st[:n_test]), set(st[n_test:])
    tr = df[df.sid.isin(train_ids)]
    te = df[df.sid.isin(test_ids)]
    test_input, test_truth = {}, {}
    for sid, g in te.groupby("sid"):
        f = g.groupby("site").first_day.min()
        b, a = set(f[f <= d].index), set(f[f > d].index)
        if b and a:
            test_input[sid], test_truth[sid] = b, a
    return tr, test_input, test_truth


def pop_order(train):
    pop = defaultdict(int)
    for t in train.values():
        for i in t:
            pop[i] += 1
    return sorted(pop, key=lambda i: (-pop[i], i)), pop


def pop_recs_u(train, test_input, k=K):
    order, _ = pop_order(train)
    return {s: [i for i in order if i not in inp][:k] for s, inp in test_input.items()}


def fill(base, train, test_input, types, k=K, by_type=False):
    order, _ = pop_order(train)
    out = {}
    for s, inp in test_input.items():
        lst = list(base[s])
        have = set(lst) | inp
        if len(lst) < k and by_type:
            tys = {types.get(i) for i in inp}
            for i in order:
                if len(lst) >= k:
                    break
                if i not in have and types.get(i) in tys:
                    lst.append(i); have.add(i)
        for i in order:
            if len(lst) >= k:
                break
            if i not in have:
                lst.append(i); have.add(i)
        out[s] = lst
    return out


def sem(train, test_input, types, week, d, hierarchy=True):
    m = semrec.SemanticModel(train, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0,
                                                      hierarchy=hierarchy))
    return {s: m.recommend(i, K, d) for s, i in test_input.items()}


rows, pus = [], []
t0 = time.time()
for pres in PRES:
    df = load(pres)
    types, week = site_types(pres)
    for d in (30, 60, 90):
        # ---------------- A: cutoff-limited, paper filter ----------------
        sp = split_paper(df, d)
        uni = sp.item_universe
        dd = df[df.site.isin(uni) & df.sid.isin(sp.train)]
        trunc = {s: set(g.site) for s, g in dd[dd.first_day <= d].groupby("sid")}
        res = dd.drop_duplicates("sid").set_index("sid").final_result
        succ_full = {s: x for s, x in sp.train.items() if res[s] in op.SUCCESS}
        arm = arm_recs(semrec.mine_pairs(trunc, SUP, CONF, 0.0), sp.test_input)
        meth = {"plain_arm": arm,
                "arm_popfill": fill(arm, trunc, sp.test_input, types),
                "arm_typefill": fill(arm, trunc, sp.test_input, types, by_type=True),
                "framework": sem(trunc, sp.test_input, types, week, d),
                "framework_nohier": sem(trunc, sp.test_input, types, week, d, hierarchy=False),
                "popularity": pop_recs_u(trunc, sp.test_input),
                "item_knn": knn_recs(trunc, sp.test_input, uni)}
        jobs = [("A_cutoff_limited", meth, sp.test_truth, uni)]
        # ---------------- B: training-only filter -----------------------
        tr, ti, tt = split_trainfilter(df, d)
        full = {s: set(g.site) for s, g in tr.groupby("sid")}
        trunc2 = {s: set(g.site) for s, g in tr[tr.first_day <= d].groupby("sid")}
        res2 = tr.drop_duplicates("sid").set_index("sid").final_result

        def keep(train):          # rare-resource filter fitted on this training data only
            cnt = defaultdict(int)
            for t in train.values():
                for i in t:
                    cnt[i] += 1
            ok = {i for i, c in cnt.items() if c >= 5}
            return {s: t & ok for s, t in train.items() if t & ok}, ok
        full_f, uni_f = keep(full)
        succ_f = {s: t for s, t in full_f.items() if res2[s] in op.SUCCESS}
        meth_b = {"popularity_all": pop_recs_u(full_f, ti),
                  "item_knn_all": knn_recs(full_f, ti, uni_f),
                  "plain_arm_all_lift1.2": arm_recs(semrec.mine_pairs(full_f, SUP, CONF, 1.2), ti),
                  "popularity_success": pop_recs_u(succ_f, ti),
                  "item_knn_success": knn_recs(succ_f, ti, uni_f),
                  "plain_arm_success_nolift": arm_recs(semrec.mine_pairs(succ_f, SUP, CONF, 0.0), ti),
                  "framework": sem(succ_f, ti, types, week, d)}
        jobs.append(("B_trainfilter_full", meth_b, tt, uni_f))
        trunc_f, uni_t = keep(trunc2)
        arm2 = arm_recs(semrec.mine_pairs(trunc_f, SUP, CONF, 0.0), ti)
        meth_c = {"plain_arm": arm2,
                  "arm_popfill": fill(arm2, trunc_f, ti, types),
                  "arm_typefill": fill(arm2, trunc_f, ti, types, by_type=True),
                  "framework": sem(trunc_f, ti, types, week, d),
                  "popularity": pop_recs_u(trunc_f, ti),
                  "item_knn": knn_recs(trunc_f, ti, uni_t)}
        jobs.append(("B_trainfilter_cutoff_limited", meth_c, tt, uni_t))
        for setting, mm, truth, u in jobs:
            for name, r in mm.items():
                pu = metrics(r, truth)
                pus.append(pu.reset_index().assign(presentation=pres, cutoff=d, method=name, setting=setting))
                rec_items = {i for l in r.values() for i in l}
                full_lists = np.mean([len(r[s]) >= K for s in truth])
                rows.append(dict(setting=setting, presentation=pres, cutoff=d, method=name,
                                 P=pu.P.mean(), R=pu.R.mean(), NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(),
                                 user_coverage=pu.has_rec.mean(), full_lists=full_lists,
                                 catalog_coverage=len(rec_items) / len(u), n_test=len(pu), n_items=len(u)))
    print(pres, f"{time.time() - t0:.0f}s", flush=True)

S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/fallback_filter_per_presentation.csv", index=False)
pd.concat(pus).to_csv(f"{OUT}/fallback_filter_per_user.csv.gz", index=False)
agg = S.groupby(["setting", "cutoff", "method"])[["P", "R", "NDCG", "Hit", "user_coverage", "full_lists",
                                                  "catalog_coverage", "n_test"]].mean().reset_index()
agg.to_csv(f"{OUT}/fallback_filter_summary.csv", index=False)
print(agg.round(3).to_string())
