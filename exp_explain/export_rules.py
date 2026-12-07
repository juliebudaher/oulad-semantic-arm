import sys; sys.path.insert(0, "./exp_chrono")
from common import *
from run_eval_presets import PRES
out = []
for pres in PRES:
    df = load(pres); types, week = site_types(pres)
    sp = op.build_split(df, "site", 60, 0.2, "success", 5, 42)
    m = semrec.SemanticModel(sp.train, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0))
    for kind, R in (("specific_pruned", m.specific), ("generalized", m.gen)):
        R = R.copy(); R.insert(0, "kind", kind); R.insert(0, "presentation", pres); out.append(R)
    print(pres, flush=True)
A = pd.concat(out, ignore_index=True)
A.to_csv("./rules/mined_rules_selected_setting_cutoff60.csv.gz", index=False)
print(A.shape, A.columns.tolist())
