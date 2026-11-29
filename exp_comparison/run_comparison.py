"""Framework vs plain ARM under the same conditions, ablation, presentation-level statistics and availability.

Single process (pinned to CPU 0 by the caller). Reuses, unmodified:
  ./exp_baselines/oulad_pipeline.py  (load_oulad, build_split, rec_popularity, rec_arm, rec_itemknn, per_user_metrics)
  ./exp_semantic/semrec.py, ontology.py (SemanticModel, mine_pairs, site_types)
Selected framework = semrec.SemanticModel(train_success, cfg=dict(min_support=0.05, min_conf=0.7,
  min_lift=0.0, union_train=None)) with recommend(..., week_pref=False) -- exactly run_tuned.py 'succ_nolift'.
Fair plain ARM = op.rec_arm on mine_pairs(train_success, 0.05, 0.7, 0.0) (max_len 2, no lift, success-only).
"""
import sys, time
import numpy as np, pandas as pd

sys.path.insert(0, "./exp_semantic")      # semrec, ontology, and (identical) oulad_pipeline
import oulad_pipeline as op
import semrec
from semrec import extend, is_general
from ontology import site_types, SUPERCLASS

CACHE = "./exp_baselines/cache"
PRES = sorted(["AAA_2013J", "AAA_2014J", "BBB_2013B", "BBB_2013J", "BBB_2014B", "BBB_2014J",
               "CCC_2014B", "CCC_2014J", "DDD_2013B", "DDD_2013J", "DDD_2014B", "DDD_2014J",
               "EEE_2013J", "EEE_2014B", "EEE_2014J", "FFF_2013B", "FFF_2013J", "FFF_2014B",
               "FFF_2014J", "GGG_2013J", "GGG_2014B", "GGG_2014J"])
CUTOFFS, KS, SEED = [30, 60, 90], [5, 10], 42
SEL = dict(min_support=0.05, min_conf=0.7, min_lift=0.0, union_train=None)
OUT = "./exp_comparison"


def to_arm(r):
    """mine_pairs output -> rec_arm format (frozenset antecedents/consequents)."""
    return pd.DataFrame({"antecedents": [frozenset([a]) for a in r.antecedent],
                         "consequents": [frozenset([c]) for c in r.consequent],
                         "support": r.support.values, "confidence": r.confidence.values, "lift": r.lift.values})


def sem_recommend_src(m, inp, k):
    """Copy of SemanticModel.recommend (closure, ranking, no week pref) that also returns the
    origin of each slot: 'spec' (resource->resource rule), 'gen_ante' (type/class antecedent ->
    resource), 'class' (class-consequent fill)."""
    ext = extend(inp, m.types)
    cand = {}

    def offer(item, key, rule):
        if item in inp:
            return
        if item not in cand or key > cand[item][0]:
            cand[item] = (key, rule)
    for a in inp:
        for r in m.by_ante_spec.get(a, ()):
            offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
    n_spec = len(cand)
    for a in ext:
        for r in m.by_ante_gen_item.get(a, ()):
            offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
    if len(cand) < k:
        for a in ext:
            for r in m.by_ante_gen_class.get(a, ()):
                for site in m.members[r.consequent]:
                    offer(site, (1, r.confidence, r.lift, 0, m.pop[site]), r)
    items = sorted(cand, key=lambda i: (cand[i][0], -int(i.split("_")[1])), reverse=True)[:k]
    src = []
    for i in items:
        r = cand[i][1]
        src.append("class" if is_general(r.consequent) else "gen_ante" if is_general(r.antecedent) else "spec")
    return items, src, n_spec


def per_user(recs, sp, k, pres, c, method):
    pu = op.per_user_metrics(recs, sp.test_truth, k).reset_index()
    pu.columns = ["sid", "P", "R", "NDCG", "Hit", "has_rec"]
    pu.insert(0, "method", method); pu.insert(0, "K", k); pu.insert(0, "cutoff", c); pu.insert(0, "presentation", pres)
    pu["n_input"] = pu.sid.map(lambda s: len(sp.test_input[s]))
    pu["n_rec"] = pu.sid.map(lambda s: len(recs.get(s, [])[:k]))
    return pu


def run(pres):
    t0 = time.time()
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    types, week = site_types(pres)
    ss = {c: op.build_split(df, "site", c, outcome_filter="success", seed=SEED) for c in CUTOFFS}
    sa = {c: op.build_split(df, "site", c, outcome_filter="all", seed=SEED) for c in CUTOFFS}
    for c in CUTOFFS:
        assert ss[c].test_input == sa[c].test_input and ss[c].test_truth == sa[c].test_truth
        assert ss[c].train == ss[60].train
    tr_s, tr_a = ss[60].train, sa[60].train

    sem = semrec.SemanticModel(tr_s, types, week, SEL)
    fair_rules = semrec.mine_pairs(tr_s, 0.05, 0.7, 0.0)
    fair_arm = to_arm(fair_rules)
    pus, pair_rows, cat_all, avail_rows = [], [], [], []

    # ---------------- framework vs plain ARM under the same conditions, all cutoffs, K 5/10 ----------------
    recs_store = {}
    for c in CUTOFFS:
        sp = ss[c]
        fair10 = op.rec_arm(sp, 10, fair_arm)
        for k in KS:
            fr = {s: l[:k] for s, l in fair10.items()}
            sr, srcs, nspec = {}, {}, {}
            for s, inp in sp.test_input.items():
                it, so, ns = sem_recommend_src(sem, inp, k)
                sr[s], srcs[s], nspec[s] = it, so, ns
            # exact-reproduction check against the original recommend()
            for s, inp in list(sp.test_input.items()):
                assert sem.recommend(inp, k, c) == sr[s]
            pus += [per_user(sr, sp, k, pres, c, "framework_selected"), per_user(fr, sp, k, pres, c, "fair_arm_success_nolift")]
            for s in sp.test_input:
                a, b = sr[s], fr[s]
                pair_rows.append(dict(presentation=pres, cutoff=c, K=k, sid=s, identical_list=a == b,
                                      identical_set=set(a) == set(b), overlap=len(set(a) & set(b)),
                                      len_sem=len(a), len_fair=len(b),
                                      n_gen_slots=sum(x != "spec" for x in srcs[s]),
                                      n_class_slots=sum(x == "class" for x in srcs[s]),
                                      n_spec_candidates=nspec[s]))
            recs_store[(c, k)] = (sr, fr, srcs)
            for mn, rr in (("framework_selected", sr), ("fair_arm_success_nolift", fr)):
                cat_all.append(dict(presentation=pres, cutoff=c, K=k, method=mn,
                                    catalog_coverage=len({i for l in rr.values() for i in l[:k]}) / len(sp.item_universe)))

    # ---------------- ablation, statistics and availability at cutoff 60, K 10 ----------------
    c, k, sp = 60, 10, ss[60]
    sr, fr, srcs = recs_store[(60, 10)]
    variants = {
        "abl_no_hierarchy": (semrec.SemanticModel(tr_s, types, week, {**SEL, "hierarchy": False}), {}),
        "abl_no_pruning": (semrec.SemanticModel(tr_s, types, week, {**SEL, "prune": False}), {}),
        "abl_no_ranking": (sem, {"ranking": False}),
        "abl_no_closure": (sem, {"closure": False}),
    }
    others = {}
    for name, (m, kw) in variants.items():
        rng = np.random.default_rng(SEED)
        others[name] = {s: m.recommend(i, k, c, rng=rng, **kw) for s, i in sp.test_input.items()}
    rules_all = semrec.mine_pairs(tr_a, 0.05, 0.7, 1.2)
    others["popularity_all"] = op.rec_popularity(sa[60], k)
    others["item_knn_all"] = op.rec_itemknn(sa[60], k)
    others["plain_arm_all"] = op.rec_arm(sa[60], k, to_arm(rules_all))
    others["popularity_success"] = op.rec_popularity(sp, k)
    others["item_knn_success"] = op.rec_itemknn(sp, k)
    for name, r in others.items():
        pus.append(per_user(r, sp, k, pres, c, name))

    # catalog coverage + diversity
    cat_rows = []
    lists = {"framework_selected": sr, "fair_arm_success_nolift": fr, **others}
    for name, r in lists.items():
        rec_items = {i for l in r.values() for i in l[:k]}
        nt, nsup = [], []
        for l in r.values():
            l = [i for i in l[:k] if i in types]
            if l:
                nt.append(len({types[i] for i in l})); nsup.append(len({SUPERCLASS.get(types[i], "?") for i in l}))
        cat_rows.append(dict(presentation=pres, method=name, catalog_coverage=len(rec_items) / len(sp.item_universe),
                             n_distinct_items=len(rec_items), n_items=len(sp.item_universe),
                             mean_distinct_types=np.mean(nt) if nt else np.nan,
                             mean_distinct_superclasses=np.mean(nsup) if nsup else np.nan,
                             n_types_in_catalog=len({types[i] for i in sp.item_universe if i in types})))
        if name not in ("framework_selected", "fair_arm_success_nolift"):
            cat_all.append(dict(presentation=pres, cutoff=c, K=k, method=name,
                                catalog_coverage=len(rec_items) / len(sp.item_universe)))

    # rule counts (selected setting)
    nop = variants["abl_no_pruning"][0]
    spec_all = nop.specific
    lift_le1 = int((spec_all.lift <= 1 + 1e-12).sum())
    rule_row = dict(presentation=pres, n_fair_rules=len(fair_rules), n_specific_before_pruning=sem.n_specific,
                    n_specific_after_pruning=sem.n_pruned, n_removed=sem.n_specific - sem.n_pruned,
                    n_removed_lift_le_1=lift_le1, n_removed_by_ancestor_rule=sem.n_specific - sem.n_pruned - lift_le1,
                    n_generalised=len(sem.gen),
                    n_gen_item_consequent=int((~semrec.is_general_series(sem.gen.consequent)).sum()) if len(sem.gen) else 0,
                    n_gen_class_consequent=int(semrec.is_general_series(sem.gen.consequent).sum()) if len(sem.gen) else 0,
                    n_train_success=len(tr_s), n_test=len(sp.test_input), n_items=len(sp.item_universe))
    assert len(fair_rules) == sem.n_specific

    # availability of the recommended resources
    d = df[df.site.isin(sp.item_universe) & df.sid.isin(set(tr_a))]
    avail = set(d[d.first_day <= c].site)
    cw = c // 7
    for name in ["framework_selected", "fair_arm_success_nolift", "popularity_success", "item_knn_success"]:
        r = lists[name]
        items = [i for l in r.values() for i in l[:k]]
        wk = [week.get(i) for i in items]
        avail_rows.append(dict(presentation=pres, method=name, n_slots=len(items),
                               n_available=sum(i in avail for i in items),
                               n_with_week=sum(w is not None for w in wk),
                               n_week_after_cutoff=sum(w is not None and w > cw for w in wk),
                               n_unavailable_and_week_after=sum((i not in avail) and (w is not None and w > cw)
                                                                for i, w in zip(items, wk))))
    truth = [i for t in sp.test_truth.values() for i in t]
    avail_rows.append(dict(presentation=pres, method="ground_truth_items", n_slots=len(truth),
                           n_available=sum(i in avail for i in truth),
                           n_with_week=sum(week.get(i) is not None for i in truth),
                           n_week_after_cutoff=sum(week.get(i) is not None and week[i] > cw for i in truth),
                           n_unavailable_and_week_after=sum((i not in avail) and week.get(i) is not None and week[i] > cw for i in truth)))
    print(pres, "done", round(time.time() - t0, 1), "s", flush=True)
    return (pd.concat(pus, ignore_index=True), pd.DataFrame(pair_rows), pd.DataFrame(cat_rows),
            rule_row, pd.DataFrame(avail_rows), pd.DataFrame(cat_all))


if __name__ == "__main__":
    t0 = time.time()
    only = sys.argv[1:] or PRES
    res = [run(p) for p in only]
    tag = "" if not sys.argv[1:] else "_test"
    pd.concat([r[0] for r in res]).to_csv(f"{OUT}/per_user_comparison{tag}.csv.gz", index=False)
    pd.concat([r[1] for r in res]).to_csv(f"{OUT}/pairs_framework_vs_fair{tag}.csv.gz", index=False)
    pd.concat([r[2] for r in res]).to_csv(f"{OUT}/catalog_diversity_per_presentation{tag}.csv", index=False)
    pd.DataFrame([r[3] for r in res]).to_csv(f"{OUT}/rule_counts{tag}.csv", index=False)
    pd.concat([r[4] for r in res]).to_csv(f"{OUT}/availability_per_presentation{tag}.csv", index=False)
    pd.concat([r[5] for r in res]).to_csv(f"{OUT}/catalog_coverage_all{tag}.csv", index=False)
    print("TOTAL", round(time.time() - t0, 1), "s")
