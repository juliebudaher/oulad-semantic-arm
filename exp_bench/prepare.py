"""Build the fixed workloads: rules (selected setting: success-only, min_support 0.05,
min_conf 0.7, NO lift threshold, pruned; = 'succ_nolift' chosen on validation) and the
student pool (all students of the presentation with >=1 pre-cutoff item, train+test,
pre-cutoff interactions only; cutoff 60). Students for S are sampled once with a fixed seed."""
import pickle, sys
import numpy as np
import oulad_pipeline as op, semrec
from ontology import site_types
for pres in sys.argv[1:]:
    df = op.load_oulad(f"./exp_semantic/cache/{pres}", [pres])
    sp = op.build_split(df, "site", 60, outcome_filter="success", seed=42)
    types, week = site_types(pres)
    m = semrec.SemanticModel(sp.train, types, week, dict(min_support=0.05, min_conf=0.7, min_lift=0.0))
    rules = m.specific.sort_values(["confidence", "lift", "antecedent", "consequent"],
                                   ascending=[False, False, True, True]).reset_index(drop=True)
    d = df[df.site.isin(sp.item_universe) & (df.first_day <= 60)]
    pool = {f"student_{s}": sorted(g.site.unique()) for s, g in d.groupby("sid")}
    ids = np.array(sorted(pool)); rng = np.random.default_rng(2026); rng.shuffle(ids)
    order = list(ids)    # S students = first S of this fixed permutation (nested samples)
    pickle.dump(dict(pres=pres, rules=rules[["antecedent", "consequent", "support", "confidence", "lift"]],
                     pool=pool, order=order, types=types, n_specific_before_prune=m.n_specific),
                open(f"data/data_{pres}.pkl", "wb"))
    print(pres, "rules before/after prune", m.n_specific, len(rules), "pool students", len(pool),
          "mean items", np.mean([len(v) for v in pool.values()]))
