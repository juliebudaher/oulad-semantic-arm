"""Ablation of the selected framework under cutoff-limited training (trunc_all), cutoffs 30/60/90."""
import sys; sys.path.insert(0, "./exp_chrono")
from common import *
from run_eval_presets import PRES
rows = []
for pres in PRES:
    df = load(pres); types, week = site_types(pres)
    for d in (30, 60, 90):
        sp = op.build_split(df, "site", d, 0.2, "all", 5, 42)
        dd = df[df.site.isin(sp.item_universe) & df.sid.isin(sp.train)]
        tr = {s: set(g.site) for s, g in dd[dd.first_day <= d].groupby("sid")}
        for name, cfg in {"full": {}, "no_hierarchy": {"hierarchy": False}, "no_pruning": {"prune": False},
                          "no_hier_no_prune": {"hierarchy": False, "prune": False}}.items():
            m = semrec.SemanticModel(tr, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0, **cfg))
            r = {s: m.recommend(i, K, d) for s, i in sp.test_input.items()}
            pu = metrics(r, sp.test_truth)
            rows.append(dict(presentation=pres, cutoff=d, variant=name, NDCG=pu.NDCG.mean(), P=pu.P.mean(),
                             user_coverage=pu.has_rec.mean(), mean_len=np.mean([len(x) for x in r.values()])))
    print(pres, flush=True)
S = pd.DataFrame(rows); S.to_csv("./exp_chrono/abl/step3_ablation_per_presentation.csv", index=False)
print(S.groupby(["cutoff", "variant"])[["NDCG", "P", "user_coverage", "mean_len"]].mean().round(4).to_string())
