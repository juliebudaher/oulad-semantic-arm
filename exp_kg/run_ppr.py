"""Knowledge-graph baseline: personalized PageRank (random walk with restart) over the knowledge graph.

Graph (undirected, unweighted): training students -- learning resources they used;
learning resource -- its activity type; activity type -- its super-class (the ontology hierarchy).
For a test student, the walk restarts uniformly on the learning resources of the student's input,
which is equivalent to adding the student as a new node. Unused catalog resources are ranked by
their stationary probability (ties by identifier). Closed world: used resources are never recommended.

Variants: ppr_kg (with the hierarchy nodes) and ppr_usage (usage graph only), so that the effect of
the hierarchy is isolated. The restart probability is selected on a validation split of the training
students at cutoff 60 (seed 42, 20%), as for the selected setting of the approach, from {0.15, 0.3, 0.5}.

Settings, same splits as the article (seed 42, 20% test, resources used by >= 5 students):
  full      : training data = complete histories; trained on the successful students and on all students
  cutoff    : training data = resources first used by the training students up to the cutoff day, no outcome filter
"""
import sys, time
from collections import defaultdict
import numpy as np, pandas as pd, scipy.sparse as sps
sys.path.insert(0, "./exp_chrono")
from common import op, semrec, site_types, load, metrics, SUP, CONF, K
from run_eval_presets import PRES
sys.path.insert(0, "./exp_semantic")
from ontology import SUPERCLASS

OUT = "./exp_kg"
SEED = 42
ALPHAS = (0.15, 0.3, 0.5)
ITERS = 50


def build_graph(train, catalog, types, hierarchy):
    students = sorted(train)
    items = sorted(catalog)
    nodes = [("s", s) for s in students] + [("r", r) for r in items]
    if hierarchy:
        tys = sorted({types.get(r, "unknown") for r in items})
        sups = sorted({SUPERCLASS.get(t, "ContentResource") for t in tys})
        nodes += [("t", t) for t in tys] + [("c", c) for c in sups]
    idx = {n: i for i, n in enumerate(nodes)}
    rows, cols = [], []
    def add(a, b):
        rows.extend([idx[a], idx[b]]); cols.extend([idx[b], idx[a]])
    for s in students:
        for r in train[s]:
            if r in catalog:
                add(("s", s), ("r", r))
    if hierarchy:
        for r in items:
            t = types.get(r, "unknown")
            add(("r", r), ("t", t))
        for t in tys:
            add(("t", t), ("c", SUPERCLASS.get(t, "ContentResource")))
    n = len(nodes)
    A = sps.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=0)).ravel()
    deg[deg == 0] = 1.0
    P = A @ sps.diags(1.0 / deg)          # column-stochastic transition matrix
    item_idx = np.array([idx[("r", r)] for r in items])
    return P, idx, items, item_idx, n


def ppr_recs(train, test_input, catalog, types, alpha, hierarchy, k=K):
    P, idx, items, item_idx, n = build_graph(train, catalog, types, hierarchy)
    sids = sorted(test_input)
    R = np.zeros((n, len(sids)))
    for j, s in enumerate(sids):
        ins = [idx[("r", r)] for r in test_input[s] if ("r", r) in idx]
        if ins:
            R[ins, j] = 1.0 / len(ins)
    X = R.copy()
    for _ in range(ITERS):
        X = (1 - alpha) * (P @ X) + alpha * R
    S = X[item_idx, :]
    out = {}
    for j, s in enumerate(sids):
        if R[:, j].sum() == 0:
            out[s] = []
            continue
        sc = S[:, j]
        order = sorted(range(len(items)), key=lambda i: (-sc[i], items[i]))
        out[s] = [items[i] for i in order if items[i] not in test_input[s] and sc[i] > 0][:k]
    return out


def sem(train, test_input, types, week, d):
    m = semrec.SemanticModel(train, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0))
    return {s: m.recommend(i, K, d) for s, i in test_input.items()}


def validation_split(df, train_ids, d):
    """Hold out 20% of the training students (seed 42); input/truth from their first-use days."""
    st = np.array(sorted(train_ids)); rng = np.random.default_rng(SEED); rng.shuffle(st)
    nv = int(len(st) * 0.2); val, fit = set(st[:nv]), set(st[nv:])
    dv = df[df.sid.isin(val)]
    vi, vt = {}, {}
    for sid, g in dv.groupby("sid"):
        f = g.groupby("site").first_day.min()
        b, a = set(f[f <= d].index), set(f[f > d].index)
        if b and a:
            vi[sid], vt[sid] = b, a
    return fit, vi, vt


# ---------------- 1. select alpha on validation (training students only, cutoff 60) ----------------
t0 = time.time()
val_rows = []
for pres in PRES:
    df = load(pres); types, week = site_types(pres)
    sp = op.build_split(df, "site", 60, 0.2, "all", 5, SEED)
    uni = sp.item_universe
    dfu = df[df.site.isin(uni)]
    fit, vi, vt = validation_split(dfu, sp.train.keys(), 60)
    res = dfu.drop_duplicates("sid").set_index("sid").final_result
    fit_succ = {s: sp.train[s] for s in fit if res[s] in op.SUCCESS}
    fit_trunc = {s: set(g.site) for s, g in dfu[dfu.sid.isin(fit) & (dfu.first_day <= 60)].groupby("sid")}
    cat_s = set().union(*fit_succ.values()) & uni
    cat_t = set().union(*fit_trunc.values()) & uni
    for a in ALPHAS:
        for hier in (True, False):
            for setting, tr, cat in (("full_success", fit_succ, cat_s), ("cutoff", fit_trunc, cat_t)):
                r = ppr_recs(tr, vi, cat, types, a, hier)
                val_rows.append(dict(presentation=pres, alpha=a, hierarchy=hier, setting=setting,
                                     NDCG=metrics(r, vt).NDCG.mean()))
    print("val", pres, f"{time.time()-t0:.0f}s", flush=True)
V = pd.DataFrame(val_rows)
V.to_csv(f"{OUT}/validation.csv", index=False)
vagg = V.groupby(["setting", "hierarchy", "alpha"]).NDCG.mean().reset_index()
print(vagg.round(4).to_string())
best = {(st, h): vagg[(vagg.setting == st) & (vagg.hierarchy == h)].sort_values("NDCG").iloc[-1].alpha
        for st in ("full_success", "cutoff") for h in (True, False)}
print("selected alpha", best, flush=True)

# ---------------- 2. test ----------------
rows, pus = [], []
for pres in PRES:
    df = load(pres); types, week = site_types(pres)
    for d in (30, 60, 90):
        sp = op.build_split(df, "site", d, 0.2, "all", 5, SEED)
        uni = sp.item_universe
        dfu = df[df.site.isin(uni) & df.sid.isin(sp.train)]
        res = dfu.drop_duplicates("sid").set_index("sid").final_result
        succ = {s: t for s, t in sp.train.items() if res[s] in op.SUCCESS}
        trunc = {s: set(g.site) for s, g in dfu[dfu.first_day <= d].groupby("sid")}
        cat_s = set().union(*succ.values()) & uni
        cat_a = set().union(*sp.train.values()) & uni
        cat_t = set().union(*trunc.values()) & uni
        jobs = {
            "full": {
                "approach": sem(succ, sp.test_input, types, week, d),
                "ppr_kg_success": ppr_recs(succ, sp.test_input, cat_s, types, best[("full_success", True)], True),
                "ppr_usage_success": ppr_recs(succ, sp.test_input, cat_s, types, best[("full_success", False)], False),
                "ppr_kg_all": ppr_recs(sp.train, sp.test_input, cat_a, types, best[("full_success", True)], True),
            },
            "cutoff": {
                "approach": sem(trunc, sp.test_input, types, week, d),
                "ppr_kg": ppr_recs(trunc, sp.test_input, cat_t, types, best[("cutoff", True)], True),
                "ppr_usage": ppr_recs(trunc, sp.test_input, cat_t, types, best[("cutoff", False)], False),
            }}
        for setting, mm in jobs.items():
            for name, r in mm.items():
                pu = metrics(r, sp.test_truth)
                pus.append(pu.reset_index().assign(presentation=pres, cutoff=d, method=name, setting=setting))
                rows.append(dict(setting=setting, presentation=pres, cutoff=d, method=name,
                                 P=pu.P.mean(), R=pu.R.mean(), NDCG=pu.NDCG.mean(), Hit=pu.Hit.mean(),
                                 user_coverage=pu.has_rec.mean(),
                                 full_lists=np.mean([len(r.get(s, [])) >= K for s in sp.test_truth]),
                                 catalog_coverage=len({i for l in r.values() for i in l}) / len(uni)))
    print("test", pres, f"{time.time()-t0:.0f}s", flush=True)

S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/ppr_per_presentation.csv", index=False)
pd.concat(pus).to_csv(f"{OUT}/ppr_per_user.csv.gz", index=False)
agg = S.groupby(["setting", "cutoff", "method"])[["P", "R", "NDCG", "Hit", "user_coverage", "full_lists",
                                                  "catalog_coverage"]].mean().reset_index()
agg.to_csv(f"{OUT}/ppr_summary.csv", index=False)
print(agg.round(4).to_string())
