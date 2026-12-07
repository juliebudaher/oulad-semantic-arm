"""Offline (user-free) properties of the explanations: framework vs plain ARM under the same conditions.
Cutoff 60, K = 10, 22 presentations; full training (paper protocol) and cutoff-limited training."""
import sys; sys.path.insert(0, "./exp_chrono")
from common import *
from run_eval_presets import PRES
from collections import defaultdict
from semrec import extend, is_general
from ontology import ANCESTORS
D, K = 60, 10
rows = []
def fw_with_rules(m, inp, types):
    cand = {}
    def offer(item, key, rule):
        if item in inp: return
        if item not in cand or key > cand[item][0]: cand[item] = (key, rule)
    for a in inp:
        for r in m.by_ante_spec.get(a, ()): offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
    ext = extend(inp, types)
    for a in ext:
        for r in m.by_ante_gen_item.get(a, ()): offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
    if len(cand) < K:
        for a in ext:
            for r in m.by_ante_gen_class.get(a, ()):
                for s in m.members[r.consequent]:
                    offer(s, (1, r.confidence, r.lift, 0, m.pop[s]), r)
    items = sorted(cand, key=lambda i: (cand[i][0], -int(i.split("_")[1])), reverse=True)[:K]
    return [(i, cand[i][1]) for i in items]
def arm_with_rules(by, inp):
    sc = {}
    for a in inp:
        for c, cf, lf in by.get(a, ()):
            if c not in inp and (cf, lf) > sc.get(c, ((-1, -1), None))[0]:
                sc[c] = ((cf, lf), (a, c, cf, lf))
    items = sorted(sc, key=lambda i: sc[i][0], reverse=True)[:K]
    return [(i, sc[i][1]) for i in items]
for pres in PRES:
    df = load(pres); types, week = site_types(pres)
    sp = op.build_split(df, "site", D, 0.2, "success", 5, 42)
    spa = op.build_split(df, "site", D, 0.2, "all", 5, 42)
    dd = df[df.site.isin(spa.item_universe) & df.sid.isin(spa.train)]
    trunc = {s: set(g.site) for s, g in dd[dd.first_day <= D].groupby("sid")}
    for setting, tr in (("full", sp.train), ("cutoff_limited", trunc)):
        m = semrec.SemanticModel(tr, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0))
        fair = semrec.mine_pairs(tr, SUP, CONF, 0.0)
        by = defaultdict(list)
        for r in fair.itertuples(index=False): by[r.antecedent].append((r.consequent, r.confidence, r.lift))
        for sid, inp in sp.test_input.items():
            ext = extend(inp, types)
            for method, recs in (("framework", fw_with_rules(m, inp, types)), ("fair_arm", arm_with_rules(by, inp))):
                for rank, (it, r) in enumerate(recs, 1):
                    if method == "framework":
                        ante, cons, cf, lf = r.antecedent, r.consequent, r.confidence, r.lift
                    else:
                        ante, cons, cf, lf = r
                    anc = ANCESTORS.get(types.get(it), ())
                    # fidelity: the cited rule fires for this student and yields this item under closed world
                    faithful = (ante in (ext if method == "framework" else inp)) and (cons == it or cons in anc) and (it not in inp)
                    rows.append(dict(presentation=pres, setting=setting, method=method, sid=sid, rank=rank,
                                     generalized_antecedent=is_general(ante), class_consequent=is_general(cons),
                                     conf=cf, lift=lf, faithful=faithful, has_path=(method == "framework" and len(anc) > 0)))
    print(pres, len(rows), flush=True)
R = pd.DataFrame(rows); R.to_csv("./results/explanations_all.csv.gz", index=False)
R["generalized"] = R.generalized_antecedent | R.class_consequent
g = R.groupby(["setting", "method", "presentation"]).agg(
    n=("sid", "size"), fidelity=("faithful", "mean"), path=("has_path", "mean"), generalized=("generalized", "mean"),
    lift_gt1=("lift", lambda x: (x > 1.0 + 1e-9).mean()), lift_ge11=("lift", lambda x: (x >= 1.1).mean()),
    median_conf=("conf", "median"), median_lift=("lift", "median"))
lists = R.groupby(["setting", "method", "presentation", "sid"]).agg(len_=("rank", "size"), anyg=("generalized_antecedent", "max"))
g2 = lists.groupby(["setting", "method", "presentation"]).agg(students=("len_", "size"), full_lists=("len_", lambda x: (x == K).mean()))
S = g.join(g2).groupby(["setting", "method"]).mean(numeric_only=True)
S.to_csv("./exp_explain/summary.csv"); g.join(g2).to_csv("./exp_explain/per_presentation.csv")
print(S.round(4).to_string())
