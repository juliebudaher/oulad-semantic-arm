"""Offline comparison of the justifications of the recommendations: approach, plain ARM under the same
conditions, and plain ARM completed with a popularity fallback or a type fallback (the baselines of the
cutoff-limited evaluation). Cutoff 60, K = 10, 22 presentations, complete and cutoff-limited training data.

For every recommendation slot we record how it is justified:
  rule          : a mined rule that fires for the student and yields the resource (closed world)
                  -> resource-specific (resource consequent) or class-level (class consequent)
  type+popular  : type fallback (activity type used by the student, then popularity)
  popular       : popularity fallback
and whether the justification contains an ontology path, and the lift of the cited rule."""
import sys; sys.path.insert(0, "./exp_chrono"); sys.path.insert(0, "./exp_explain")
from common import *
from run_eval_presets import PRES
from collections import defaultdict
from semrec import extend, is_general
from ontology import ANCESTORS
import importlib.util
spec = importlib.util.spec_from_file_location("em", "./exp_explain/explain_metrics.py")
src = open("./exp_explain/explain_metrics.py").read().split("for pres in PRES:")[0]
ns = {}; exec(src, ns)
fw_with_rules, arm_with_rules = ns["fw_with_rules"], ns["arm_with_rules"]
D, K = 60, 10


def pop_order(train):
    pop = defaultdict(int)
    for t in train.values():
        for i in t:
            pop[i] += 1
    return sorted(pop, key=lambda i: (-pop[i], i))


def complete(base, inp, order, types, by_type):
    """base: list of (item, rule); returns list of (item, justification, rule)"""
    out = [(i, "rule", r) for i, r in base]
    have = {i for i, _ in base} | set(inp)
    if by_type:
        tys = {types.get(i) for i in inp}
        for i in order:
            if len(out) >= K: break
            if i not in have and types.get(i) in tys:
                out.append((i, "type+popular", None)); have.add(i)
    for i in order:
        if len(out) >= K: break
        if i not in have:
            out.append((i, "popular", None)); have.add(i)
    return out


rows = []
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
        order = pop_order(tr)
        for sid, inp in sp.test_input.items():
            ext = extend(inp, types)
            arm = arm_with_rules(by, inp)
            meth = {"approach": [(i, "rule", r) for i, r in fw_with_rules(m, inp, types)],
                    "plain_arm": [(i, "rule", r) for i, r in arm],
                    "arm_popfill": complete(arm, inp, order, types, False),
                    "arm_typefill": complete(arm, inp, order, types, True)}
            for method, recs in meth.items():
                for rank, (it, just, r) in enumerate(recs, 1):
                    if just == "rule":
                        if method == "approach":
                            ante, cons, cf, lf = r.antecedent, r.consequent, r.confidence, r.lift
                        else:
                            ante, cons, cf, lf = r
                        anc = ANCESTORS.get(types.get(it), ())
                        faithful = (ante in (ext if method == "approach" else inp)) and (cons == it or cons in anc) and it not in inp
                        rows.append(dict(presentation=pres, setting=setting, method=method, sid=sid, rank=rank,
                                         just="rule" if faithful else "unfaithful", resource_specific=not is_general(cons),
                                         generalized=is_general(ante) or is_general(cons),
                                         has_path=(method == "approach"), lift=lf))
                    else:
                        rows.append(dict(presentation=pres, setting=setting, method=method, sid=sid, rank=rank,
                                         just=just, resource_specific=False, generalized=False, has_path=False, lift=None))
    print(pres, len(rows), flush=True)

R = pd.DataFrame(rows)
R.to_csv("./results/expl_compare_all.csv.gz", index=False)
R["is_rule"] = R.just == "rule"
R["rule_specific"] = R.is_rule & R.resource_specific
R["rule_lift11"] = R.is_rule & (R.lift >= 1.1)
per = R.groupby(["setting", "method", "presentation"]).agg(
    slots=("rank", "size"), rule=("is_rule", "mean"), rule_specific=("rule_specific", "mean"),
    popular=("just", lambda x: (x == "popular").mean()), type_popular=("just", lambda x: (x == "type+popular").mean()),
    unfaithful=("just", lambda x: (x == "unfaithful").mean()), path=("has_path", "mean"),
    rule_lift11=("rule_lift11", "mean"))
st = R.groupby(["setting", "method", "presentation", "sid"]).size().rename("len_")
full = st.groupby(["setting", "method", "presentation"]).agg(lambda x: (x == K).mean()).rename("full_lists")
allrule = R.groupby(["setting", "method", "presentation", "sid"]).agg(n=("rank", "size"), r=("is_rule", "sum"))
allrule["all10_rule"] = (allrule.n == K) & (allrule.r == K)
a10 = allrule.groupby(["setting", "method", "presentation"]).all10_rule.mean()
P = per.join(full).join(a10)
P.to_csv("./exp_explain/expl_compare_per_presentation.csv")
S = P.groupby(["setting", "method"]).mean(numeric_only=True)
S.to_csv("./exp_explain/expl_compare_summary.csv")
print(S.round(4).to_string())
