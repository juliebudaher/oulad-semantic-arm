"""Evaluation of rec_semantic and its ablations on all 22 OULAD presentations.

Phase 1 (validation, train students only): decide the week-preference rule for
class-level (generalised) candidates. Phase 2 (test): run all variants with that rule fixed.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import oulad_pipeline as op
import semrec
from ontology import site_types

CACHE = "./exp_semantic/cache"
PRES = sorted(["AAA_2013J", "AAA_2014J", "BBB_2013B", "BBB_2013J", "BBB_2014B", "BBB_2014J",
               "CCC_2014B", "CCC_2014J", "DDD_2013B", "DDD_2013J", "DDD_2014B", "DDD_2014J",
               "EEE_2013J", "EEE_2014B", "EEE_2014J", "FFF_2013B", "FFF_2013J", "FFF_2014B",
               "FFF_2014J", "GGG_2013J", "GGG_2014B", "GGG_2014J"])
CUTOFFS, KS = [30, 60, 90], [5, 10]
CFG = dict(min_support=0.05, min_conf=0.7, min_lift=1.2)
SEED = 42


def per_user(recs, split, k, pres, cutoff, method):
    pu = op.per_user_metrics(recs, split.test_truth, k)
    pu.columns = ["P", "R", "NDCG", "Hit", "has_rec"]
    pu = pu.reset_index()
    pu.insert(0, "method", method)
    pu.insert(0, "K", k)
    pu.insert(0, "cutoff", cutoff)
    pu.insert(0, "presentation", pres)
    pu["n_input"] = pu.sid.map(lambda s: len(split.test_input[s]))
    return pu


def catalog(recs, split, k):
    rec = {i for l in recs.values() for i in l[:k]}
    return len(rec) / len(split.item_universe)


def hybrid(recs, pop_recs, k):
    out = {}
    for s, r in recs.items():
        r = list(r[:k])
        for i in pop_recs[s]:
            if len(r) >= k:
                break
            if i not in r:
                r.append(i)
        out[s] = r
    return out


# ---------------------------------------------------------------------------
def validation(pres):
    """Carve 20% of TRAIN students (all outcomes) as validation users; mine on the
    remaining successful train students. Test students are never touched."""
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    full = op.build_split(df, "site", 60, outcome_filter="all", seed=SEED)
    types, week = site_types(pres)
    train_ids = np.array(sorted(full.train))
    rng = np.random.default_rng(SEED + 1)
    rng.shuffle(train_ids)
    nv = int(len(train_ids) * 0.2)
    val_ids, fit_ids = set(train_ids[:nv]), set(train_ids[nv:])
    fit = {s: full.train[s] for s in fit_ids if full.train_outcomes[s] in op.SUCCESS}
    # same item filter as build_split (already applied to df through full.item_universe)
    d = df[df.site.isin(full.item_universe) & df.sid.isin(val_ids)]
    rows = []
    model = semrec.SemanticModel(fit, types, week, CFG)
    for cutoff in [60]:
        vin, vtr = {}, {}
        for sid, g in d.groupby("sid"):
            b = set(g[g.first_day <= cutoff].site)
            a = set(g[g.first_day > cutoff].site) - b
            if a and b:
                vin[sid], vtr[sid] = b, a
        vs = op.Split(fit, vin, vtr, full.item_universe, {})
        for wp in [False, True]:
            for k in [10]:
                recs = {s: model.recommend(i, k, cutoff, week_pref=wp) for s, i in vin.items()}
                m = op.per_user_metrics(recs, vtr, k).mean()
                rows.append(dict(presentation=pres, cutoff=cutoff, K=k, week_pref=wp,
                                 NDCG=m[f"NDCG@{k}"], P=m[f"P@{k}"], n_val=len(vin)))
    return rows


# ---------------------------------------------------------------------------
def run_pres(args):
    pres, week_pref = args
    t_all = time.time()
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    types, week = site_types(pres)
    pu_rows, summ = [], []
    split_s = {c: op.build_split(df, "site", c, outcome_filter="success", seed=SEED) for c in CUTOFFS}
    split_a = op.build_split(df, "site", 60, outcome_filter="all", seed=SEED)
    assert set(split_a.test_input) == set(split_s[60].test_input)

    t = time.time()
    full = semrec.SemanticModel(split_s[60].train, types, week, CFG)
    t_fit = time.time() - t
    variants_cfg = {
        "sem_full": (full, {}),
        "sem_no_hierarchy": (semrec.SemanticModel(split_s[60].train, types, week, {**CFG, "hierarchy": False}), {}),
        "sem_no_pruning": (semrec.SemanticModel(split_s[60].train, types, week, {**CFG, "prune": False}), {}),
        "sem_all_students": (semrec.SemanticModel(split_a.train, types, week, CFG), {}),
        "sem_no_ranking": (full, {"ranking": False}),
        "sem_no_closure": (full, {"closure": False}),
    }
    # number of rules (specific level, max_len=2) and a max_len=3 redundancy statistic
    t = time.time()
    n3, n3k = semrec.count_len3_rules(split_s[60].train, CFG["min_support"], CFG["min_conf"], CFG["min_lift"])
    t3 = time.time() - t
    # check: specific rules == baseline mine_rules output
    base_rules = op.mine_rules(split_s[60], 0.05, 0.7, 1.2, 2)
    rule_stats = dict(presentation=pres, n_rules_specific=full.n_specific, n_rules_after_pruning=full.n_pruned,
                      n_rules_generalised=len(full.gen),
                      n_gen_class_consequent=int(semrec.is_general_series(full.gen.consequent).sum()) if len(full.gen) else 0,
                      n_rules_len3=n3, n_rules_len3_after_subset_pruning=n3k, len3_seconds=round(t3, 1),
                      baseline_mine_rules=len(base_rules), fit_seconds=round(t_fit, 2),
                      n_train_success=len(split_s[60].train), n_train_all=len(split_a.train),
                      n_items=len(split_s[60].item_universe))
    for cutoff in CUTOFFS:
        sp = split_s[cutoff]
        rng_seed = SEED
        for k in KS:
            ab = cutoff == 60 and k == 10
            pop = op.rec_popularity(sp, k)
            methods = {}
            times = {}
            for name, (model, kw) in variants_cfg.items():
                if not ab and name != "sem_full":
                    continue
                rng = np.random.default_rng(rng_seed)
                t = time.time()
                methods[name] = {s: model.recommend(i, k, cutoff, week_pref=week_pref, rng=rng, **kw)
                                 for s, i in sp.test_input.items()}
                times[name] = time.time() - t
            methods["sem_full+pop_hybrid"] = hybrid(methods["sem_full"], pop, k)
            times["sem_full+pop_hybrid"] = times["sem_full"]
            # references on the identical split (popularity / plain ARM), for cold-start + sanity
            methods["ref_popularity"] = pop
            t = time.time()
            methods["ref_plain_arm"] = op.rec_arm(sp, k, base_rules)
            times["ref_plain_arm"] = time.time() - t
            times["ref_popularity"] = 0.0
            for name, recs in methods.items():
                pu = per_user(recs, sp, k, pres, cutoff, name)
                pu_rows.append(pu)
                cs = pu[pu.n_input <= 5]
                n_rules = {"sem_no_hierarchy": variants_cfg["sem_no_hierarchy"][0],
                           "sem_no_pruning": variants_cfg["sem_no_pruning"][0],
                           "sem_all_students": variants_cfg["sem_all_students"][0]}.get(name, full)
                summ.append(dict(presentation=pres, cutoff=cutoff, K=k, method=name,
                                 P=pu.P.mean(), R=pu.R.mean(), NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(),
                                 user_coverage=pu.has_rec.mean(), catalog_coverage=catalog(recs, sp, k),
                                 n_test=len(pu), n_coldstart=len(cs),
                                 coldstart_coverage=cs.has_rec.mean() if len(cs) else np.nan,
                                 n_rules_before=n_rules.n_specific if name.startswith("sem") else len(base_rules) if name == "ref_plain_arm" else np.nan,
                                 n_rules_after=n_rules.n_pruned if name.startswith("sem") else np.nan,
                                 n_rules_generalised=len(n_rules.gen) if name.startswith("sem") else np.nan,
                                 rec_seconds=times[name], fit_seconds=t_fit))
    print(pres, "done", round(time.time() - t_all, 1), flush=True)
    return pd.concat(pu_rows), pd.DataFrame(summ), rule_stats


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time()
    with Pool(procs) as pool:
        val = [r for rows in pool.map(validation, PRES) for r in rows]
    val = pd.DataFrame(val)
    val.to_csv("validation.csv", index=False)
    vm = val.groupby("week_pref")[["NDCG", "P"]].mean()
    print(vm)
    week_pref = bool(vm.NDCG.idxmax()) if vm.NDCG.max() - vm.NDCG.min() > 1e-9 else False
    json.dump({"week_pref": week_pref, "validation_means": vm.reset_index().to_dict("records"),
               "rule": "pick week_pref with higher mean validation NDCG@10 (cutoff 60); ties -> False"},
              open("validation_decision.json", "w"), indent=2)
    print("week_pref chosen:", week_pref, round(time.time() - t0, 1))
    with Pool(procs) as pool:
        res = pool.map(run_pres, [(p, week_pref) for p in PRES])
    pu = pd.concat([r[0] for r in res])
    pu.to_parquet("per_user.parquet", index=False)
    per_pres = pd.concat([r[1] for r in res])
    per_pres.to_csv("summary_per_presentation.csv", index=False)
    pd.DataFrame([r[2] for r in res]).to_csv("rule_stats.csv", index=False)
    agg = per_pres.groupby(["cutoff", "K", "method"]).mean(numeric_only=True).reset_index()
    # cold-start coverage pooled over all cold-start users
    cs = pu[pu.n_input <= 5].groupby(["cutoff", "K", "method"]).has_rec.agg(["mean", "size"])
    cs.columns = ["coldstart_coverage_pooled", "n_coldstart_pooled"]
    agg = agg.merge(cs.reset_index(), on=["cutoff", "K", "method"], how="left")
    agg.to_csv("summary.csv", index=False)
    print(agg[(agg.cutoff == 60) & (agg.K == 10)].round(4).to_string())
    print("total seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
