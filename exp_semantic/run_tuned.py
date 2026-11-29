"""Validation-selected fix for the success-filter/lift problem (added after the
pre-specified run). Candidates are fixed in advance; the one with the best mean
validation NDCG@10 (cutoff 60, 20% of TRAIN students, all 22 presentations) is then
run once on test at all cutoffs/K, plus its popularity hybrid."""
import json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import oulad_pipeline as op, semrec
from ontology import site_types
from run_eval import CACHE, PRES, CUTOFFS, KS, SEED, per_user, catalog, hybrid

CANDS = {  # name -> (min_lift, union with all-student rules)
    "succ_lift1.2": (1.2, False), "succ_lift1.1": (1.1, False), "succ_lift1.0": (1.0, False), "succ_nolift": (0.0, False),
    "union_lift1.2": (1.2, True), "union_lift1.0": (1.0, True)}

def cfg(name, all_train):
    lift, union = CANDS[name]
    return dict(min_support=0.05, min_conf=0.7, min_lift=lift, union_train=all_train if union else None)

def validation(pres):
    df = op.load_oulad(f"{CACHE}/{pres}", [pres])
    full = op.build_split(df, "site", 60, outcome_filter="all", seed=SEED)
    types, week = site_types(pres)
    ids = np.array(sorted(full.train)); rng = np.random.default_rng(SEED + 1); rng.shuffle(ids)
    nv = int(len(ids) * 0.2); val, fit_ids = set(ids[:nv]), ids[nv:]
    fit_all = {s: full.train[s] for s in fit_ids}
    fit = {s: t for s, t in fit_all.items() if full.train_outcomes[s] in op.SUCCESS}
    d = df[df.site.isin(full.item_universe) & df.sid.isin(val)]
    vin, vtr = {}, {}
    for sid, g in d.groupby("sid"):
        b = set(g[g.first_day <= 60].site); a = set(g[g.first_day > 60].site) - b
        if a and b: vin[sid], vtr[sid] = b, a
    rows = []
    for name in CANDS:
        m = semrec.SemanticModel(fit, types, week, cfg(name, fit_all))
        recs = {s: m.recommend(i, 10, 60) for s, i in vin.items()}
        pu = op.per_user_metrics(recs, vtr, 10)
        rows.append(dict(presentation=pres, candidate=name, NDCG=pu["NDCG@10"].mean(),
                         coverage=pu.has_rec.mean(), n_rules=m.n_pruned))
    return rows

def test(args):
    pres, name = args
    df = op.load_oulad(f"{CACHE}/{pres}", [pres]); types, week = site_types(pres)
    all60 = op.build_split(df, "site", 60, outcome_filter="all", seed=SEED)
    out, summ = [], []
    for c in CUTOFFS:
        sp = op.build_split(df, "site", c, outcome_filter="success", seed=SEED)
        t = time.time(); m = semrec.SemanticModel(sp.train, types, week, cfg(name, all60.train)); tf = time.time() - t
        for k in KS:
            r = {s: m.recommend(i, k, c) for s, i in sp.test_input.items()}
            meth = {f"sem_tuned[{name}]": r, f"sem_tuned[{name}]+pop_hybrid": hybrid(r, op.rec_popularity(sp, k), k)}
            for mn, rr in meth.items():
                pu = per_user(rr, sp, k, pres, c, mn); out.append(pu); cs = pu[pu.n_input <= 5]
                summ.append(dict(presentation=pres, cutoff=c, K=k, method=mn, P=pu.P.mean(), R=pu.R.mean(),
                                 NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(), user_coverage=pu.has_rec.mean(),
                                 catalog_coverage=catalog(rr, sp, k), n_test=len(pu), n_coldstart=len(cs),
                                 coldstart_coverage=cs.has_rec.mean() if len(cs) else np.nan,
                                 n_rules_before=m.n_specific, n_rules_after=m.n_pruned,
                                 n_rules_generalised=len(m.gen), fit_seconds=tf))
    print(pres, "tuned done", flush=True)
    return pd.concat(out), pd.DataFrame(summ)

if __name__ == "__main__":
    with Pool(2) as p:
        v = pd.DataFrame([r for rows in p.map(validation, PRES) for r in rows])
    v.to_csv("validation_tuning.csv", index=False)
    vm = v.groupby("candidate")[["NDCG", "coverage", "n_rules"]].mean().sort_values("NDCG", ascending=False)
    print(vm); best = vm.index[0]
    json.dump({"chosen": best, "means": vm.reset_index().to_dict("records")}, open("validation_tuning_decision.json", "w"), indent=2)
    with Pool(2) as p:
        res = p.map(test, [(q, best) for q in PRES])
    pd.concat([r[0] for r in res]).to_parquet("per_user_tuned.parquet", index=False)
    s = pd.concat([r[1] for r in res]); s.to_csv("summary_tuned_per_presentation.csv", index=False)
    s.groupby(["cutoff", "K", "method"]).mean(numeric_only=True).reset_index().to_csv("summary_tuned.csv", index=False)
    print("done")
