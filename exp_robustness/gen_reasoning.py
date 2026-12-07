"""Execution of ALL rule kinds (not only resource -> resource) in the
four rule languages, with a check against the Python implementation of the framework.

Rule kinds (a => c):
  RR  resource -> resource          CR  class -> resource
  RC  resource -> class             CC  class -> class
Semantics (section 6.2 of the paper): a rule applies to student s when s used a (or a member of
class a); it recommends c if c is a resource not used by s, and every catalog resource r of class
c not used by s if c is a class:  Rec(s, C) = { r in C | r not in I_s }.
Every engine outputs triples (student, rule, resource). Class consequents are expanded into their
members at compilation time for OWL and SWRL (one eligibility class per (rule, member)), because a
class expression classifies students and cannot bind the recommended resource; SPARQL and SHACL
evaluate the class membership with rdf:type/rdfs:subClassOf* paths.

usage: python gen_reasoning.py suite                 # synthetic test suite, all engines
       python gen_reasoning.py real PRES N_STUDENTS  # subset of real rules, all engines
       python gen_reasoning.py lists                 # SPARQL (Oxigraph), all rules, 22 presentations,
                                                     # top-10 lists rebuilt from triples vs framework
"""
import json, os, sys, time
from collections import defaultdict
import pandas as pd

sys.path.insert(0, "./exp_chrono")
sys.path.insert(0, "./exp_semantic")
NS = "https://w3id.org/oulad-edu#"
OUT = "./exp_robustness/gen"
os.makedirs(OUT, exist_ok=True)
from ontology import ANCESTORS, SUPERCLASS, class_name   # noqa: E402

K = 10


def cls_iri(x):            # "T:url" -> "URL", "S:ContentResource" -> "ContentResource"
    return class_name(x[2:]) if x.startswith("T:") else x[2:]


def is_cls(x):
    return x.startswith("T:") or x.startswith("S:")


def kind(a, c):
    return ("C" if is_cls(a) else "R") + ("C" if is_cls(c) else "R")


# ---------------------------------------------------------------------------
# reference (independent re-implementation of the semantics)
# ---------------------------------------------------------------------------
def members_of(types, catalog):
    m = defaultdict(set)
    for s in catalog:
        for anc in ANCESTORS[types[s]]:
            m[anc].add(s)
    return m


def reference(rules, students, types, catalog):
    mem = members_of(types, catalog)
    out = set()
    for s, items in students.items():
        inp = set(items)
        ext = set(inp)
        for i in inp:
            ext |= set(ANCESTORS[types[i]])
        for rid, a, c in zip(rules.rid, rules.antecedent, rules.consequent):
            if a not in ext:
                continue
            for r in (mem[c] if is_cls(c) else {c}):
                if r not in inp:
                    out.add((s, rid, r))
    return out


# ---------------------------------------------------------------------------
# RDF data graph (shared by SPARQL and SHACL)
# ---------------------------------------------------------------------------
def data_graph(students, types, catalog, sites):
    from rdflib import Graph, Namespace, RDF, RDFS, Literal
    E = Namespace(NS)
    g = Graph()
    for s, items in students.items():
        g.add((E[s], RDF.type, E.Student))
        for i in items:
            g.add((E[s], E.usedResource, E[i]))
    for site in sites:
        g.add((E[site], RDF.type, E[class_name(types[site])]))
    for site in catalog:
        g.add((E[site], E.inCatalog, Literal(True)))
    for t, sup in SUPERCLASS.items():
        g.add((E[class_name(t)], RDFS.subClassOf, E[sup]))
    return g


def term(x):
    return f"edu:{cls_iri(x)}" if is_cls(x) else f"edu:{x}"


ANTE = {"R": "?s edu:usedResource ?a .",
        "C": "?s edu:usedResource ?x . ?x a/rdfs:subClassOf* ?a ."}
CONS = {"R": "BIND(?c AS ?r)",
        "C": "?r edu:inCatalog true ; a/rdfs:subClassOf* ?c ."}


def sparql_update(rules):
    ops = []
    for k in ("RR", "CR", "RC", "CC"):
        sub = rules[rules.kind == k]
        if not len(sub):
            continue
        vals = " ".join(f"(edu:rule_{rid} {term(a)} {term(c)})"
                        for rid, a, c in zip(sub.rid, sub.antecedent, sub.consequent))
        ops.append(f"""PREFIX edu: <{NS}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
INSERT {{ ?rec edu:student ?s ; edu:rule ?rule ; edu:resource ?r }}
WHERE {{
  VALUES (?rule ?a ?c) {{ {vals} }}
  ?s a edu:Student . {ANTE[k[0]]}
  {CONS[k[1]]}
  FILTER NOT EXISTS {{ ?s edu:usedResource ?r }}
  BIND(IRI(CONCAT(STR(?rule), "__", STRAFTER(STR(?s), "#"), "__", STRAFTER(STR(?r), "#"))) AS ?rec)
}}""")
    return ops


def triples_from_graph(g):
    from rdflib import Namespace
    E = Namespace(NS)
    out = set()
    for rec in set(g.subjects(E.rule, None)):
        s = str(g.value(rec, E.student)).split("#")[1]
        rid = int(str(g.value(rec, E.rule)).split("rule_")[1])
        r = str(g.value(rec, E.resource)).split("#")[1]
        out.add((s, rid, r))
    return out


def run_rdflib(rules, students, types, catalog, sites):
    g = data_graph(students, types, catalog, sites)
    t = time.time()
    for q in sparql_update(rules):
        g.update(q)
    return triples_from_graph(g), time.time() - t


def run_oxigraph(rules, students, types, catalog, sites):
    import pyoxigraph as ox
    st = ox.Store()
    st.bulk_load(data_graph(students, types, catalog, sites).serialize(format="nt").encode(),
                 format=ox.RdfFormat.N_TRIPLES)
    t = time.time()
    for q in sparql_update(rules):
        st.update(q)
    q = f"""PREFIX edu: <{NS}> SELECT ?s ?rule ?r WHERE {{ ?x edu:student ?s ; edu:rule ?rule ; edu:resource ?r }}"""
    out = {(b["s"].value.split("#")[1], int(b["rule"].value.split("rule_")[1]), b["r"].value.split("#")[1])
           for b in st.query(q)}
    return out, time.time() - t


def shacl_shapes(rules):
    L = [f"@prefix edu: <{NS}> .", "@prefix sh: <http://www.w3.org/ns/shacl#> .",
         "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", "",
         "edu:RecommendationShape a sh:NodeShape ;", "  sh:targetClass edu:Student ;"]
    rl = []
    for i, (rid, a, c, k) in enumerate(zip(rules.rid, rules.antecedent, rules.consequent, rules.kind)):
        ante = (f"$this edu:usedResource {term(a)} ." if k[0] == "R"
                else f"$this edu:usedResource ?x . ?x a/rdfs:subClassOf* {term(a)} .")
        cons = (f"BIND({term(c)} AS ?r)" if k[1] == "R"
                else f"?r edu:inCatalog true ; a/rdfs:subClassOf* {term(c)} .")
        rl.append(f"""  sh:rule [ a sh:SPARQLRule ; sh:order {i} ;
      sh:construct \"\"\"PREFIX edu: <{NS}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
CONSTRUCT {{ ?rec edu:student $this ; edu:rule edu:rule_{rid} ; edu:resource ?r }}
WHERE {{ {ante}
        {cons}
        FILTER NOT EXISTS {{ $this edu:usedResource ?r }}
        BIND(IRI(CONCAT("{NS}rule_{rid}__", STRAFTER(STR($this), "#"), "__", STRAFTER(STR(?r), "#"))) AS ?rec) }}\"\"\" ]""")
    L.append(" ;\n".join(rl) + " .")
    return "\n".join(L)


def run_shacl(rules, students, types, catalog, sites):
    import pyshacl
    from rdflib import Graph
    g = data_graph(students, types, catalog, sites)
    sh = Graph().parse(data=shacl_shapes(rules), format="turtle")
    t = time.time()
    pyshacl.validate(g, shacl_graph=sh, advanced=True, inplace=True, iterate_rules=False)
    return triples_from_graph(g), time.time() - t


# ---------------------------------------------------------------------------
# OWL DL and SWRL (owlready2)
# ---------------------------------------------------------------------------
def build_owl(rules, students, types, catalog, sites, swrl=False, legacy=False):
    from owlready2 import (AllDifferent, ObjectProperty, OneOf, Not, Thing, get_ontology, Imp)
    onto = get_ontology(NS.rstrip("#") + ("_swrl" if swrl else "_owl"))
    mem = members_of(types, catalog)
    with onto:
        class Student(Thing): pass
        class LearningResource(Thing): pass
        sup = {s: type(s, (LearningResource,), {}) for s in set(SUPERCLASS.values())}
        typ = {t: type(class_name(t), (sup[s],), {}) for t, s in SUPERCLASS.items()}

        class usedResource(ObjectProperty):
            domain = [Student]; range = [LearningResource]
        res = {i: typ[types[i]](i) for i in sorted(sites)}
        AllDifferent(list(res.values()))
        for s, items in students.items():
            st = Student(s)
            st.usedResource = [res[i] for i in items]
            st.is_a.append(usedResource.only(OneOf([res[i] for i in items])))

        def C(x):            # OWL class of a hierarchy item
            return sup[x[2:]] if x.startswith("S:") else typ[x[2:]]
        out_cls = {}
        notused = {}
        for rid, a, c, k in zip(rules.rid, rules.antecedent, rules.consequent, rules.kind):
            if legacy and k[1] == "C":
                # encoding of the previous appendix: eligible only if NO member of the class was used
                R = type(f"Legacy_{rid}", (Thing,), {})
                ante = usedResource.value(res[a]) if k[0] == "R" else usedResource.some(C(a))
                R.equivalent_to = [Student & ante & Not(usedResource.some(C(c)))]
                for r in sorted(mem[c]):
                    out_cls[(rid, r)] = R
                continue
            targets = sorted(mem[c]) if k[1] == "C" else [c]
            for r in targets:
                R = type(f"Rec__{rid}__{r}", (Thing,), {})
                out_cls[(rid, r)] = R
                if swrl:
                    if r not in notused:
                        nu = type(f"NotUsed_{r}", (Thing,), {})
                        nu.equivalent_to = [Not(usedResource.value(res[r]))]
                        notused[r] = nu
                    imp = Imp()
                    body = (f"usedResource(?s, {a})" if k[0] == "R"
                            else f"usedResource(?s, ?x), {C(a).name}(?x)")
                    imp.set_as_rule(f"Student(?s), {body}, NotUsed_{r}(?s) -> Rec__{rid}__{r}(?s)")
                else:
                    ante = usedResource.value(res[a]) if k[0] == "R" else usedResource.some(C(a))
                    R.equivalent_to = [Student & ante & Not(usedResource.value(res[r]))]
    return onto, out_cls


def run_owl(rules, students, types, catalog, sites, reasoner, swrl=False, legacy=False):
    import owlready2
    owlready2.reasoning.JAVA_MEMORY = 4000
    pj = "./exp_semantic/pellet_java21"
    owlready2.reasoning._PELLET_CLASSPATH = os.pathsep.join(
        os.path.join(pj, p) for p in os.listdir(pj) if p.endswith(".jar"))
    onto, out_cls = build_owl(rules, students, types, catalog, sites, swrl, legacy)
    t = time.time()
    with onto:
        if reasoner == "hermit":
            owlready2.sync_reasoner_hermit(onto, infer_property_values=False, debug=0)
        else:
            owlready2.sync_reasoner_pellet(onto, infer_property_values=False, debug=0)
    el = time.time() - t
    out = set()
    for (rid, r), R in out_cls.items():
        for ind in R.instances():
            if ind.name in students:
                out.add((ind.name, rid, r))
    return out, el


ENGINES = {"sparql_oxigraph": run_oxigraph, "sparql_rdflib": run_rdflib, "shacl_pyshacl": run_shacl,
           "owl_hermit": lambda *a: run_owl(*a, "hermit"), "owl_pellet": lambda *a: run_owl(*a, "pellet"),
           "swrl_pellet": lambda *a: run_owl(*a, "pellet", swrl=True)}


def run_engine(name, rules, students, types, catalog):
    """Each engine in a fresh process (owlready2 keeps a global world)."""
    import pickle, subprocess
    sites = set(catalog) | {i for v in students.values() for i in v} | \
        {x for x in list(rules.antecedent) + list(rules.consequent) if not is_cls(x)}
    p = f"{OUT}/job.pkl"
    pickle.dump(dict(name=name, rules=rules, students=students, types=types, catalog=catalog, sites=sites),
                open(p, "wb"))
    r = subprocess.run([sys.executable, __file__, "_one", p], capture_output=True, text=True, timeout=900)
    if r.returncode:
        print(r.stderr[-2000:])
        return None, None
    d = pickle.load(open(p + ".out", "rb"))
    return d["triples"], d["seconds"]


def one(p):
    import pickle
    d = pickle.load(open(p, "rb"))
    if d["name"] == "owl_pellet_legacy":
        f = lambda *a: run_owl(*a, "pellet", legacy=True)
    else:
        f = ENGINES[d["name"]]
    tr, el = f(d["rules"], d["students"], d["types"], d["catalog"], d["sites"])
    pickle.dump(dict(triples=tr, seconds=el), open(p + ".out", "wb"))


# ---------------------------------------------------------------------------
def suite():
    types = {"o1": "oucontent", "o2": "oucontent", "u1": "url", "u2": "url", "u3": "url",
             "q1": "quiz", "f1": "forumng"}
    catalog = sorted(types)
    rules = pd.DataFrame([(1, "o1", "q1"), (2, "T:oucontent", "f1"), (3, "o1", "T:url"),
                          (4, "S:InteractiveActivity", "T:url")], columns=["rid", "antecedent", "consequent"])
    rules["kind"] = [kind(a, c) for a, c in zip(rules.antecedent, rules.consequent)]
    students = {"s_none_url": ["o1"],               # used no URL
                "s_some_url": ["o1", "u1", "q1"],   # used one of three URLs
                "s_all_url": ["o2", "u1", "u2", "u3", "q1"],   # used every URL
                "s_no_antecedent": ["f1"],
                "s_all_consequents": ["o1", "q1", "f1", "u1", "u2", "u3"]}
    expected = {("s_none_url", 1, "q1"), ("s_none_url", 2, "f1"), ("s_none_url", 3, "u1"),
                ("s_none_url", 3, "u2"), ("s_none_url", 3, "u3"),
                ("s_some_url", 2, "f1"), ("s_some_url", 3, "u2"), ("s_some_url", 3, "u3"),
                ("s_some_url", 4, "u2"), ("s_some_url", 4, "u3"),
                ("s_all_url", 2, "f1")}
    ref = reference(rules, students, types, catalog)
    rows = [dict(engine="python_reference", n_triples=len(ref), equal_expected=ref == expected)]
    for e in list(ENGINES) + ["owl_pellet_legacy"]:
        tr, el = run_engine(e, rules, students, types, catalog)
        rows.append(dict(engine=e, n_triples=None if tr is None else len(tr),
                         equal_expected=tr == expected,
                         missing=sorted(expected - tr) if tr is not None else None,
                         extra=sorted(tr - expected) if tr is not None else None))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/suite.csv", index=False)


def model_for(pres, d=60, setting="complete"):
    from common import op, semrec, site_types, load, SUP, CONF
    df = load(pres)
    types, week = site_types(pres)
    if setting == "complete":
        sp = op.build_split(df, "site", d, 0.2, "success", 5, 42)
        train = sp.train
    else:
        sp = op.build_split(df, "site", d, 0.2, "all", 5, 42)
        dd = df[df.site.isin(sp.item_universe) & df.sid.isin(sp.train)]
        train = {s: set(g.site) for s, g in dd[dd.first_day <= d].groupby("sid")}
    m = semrec.SemanticModel(train, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0))
    spec = m.specific.assign(tier=3)
    gen = m.gen.assign(tier=lambda x: [1 if is_cls(c) else 3 for c in x.consequent])
    rules = pd.concat([spec, gen], ignore_index=True)[["antecedent", "consequent", "confidence", "lift", "tier"]]
    rules["rid"] = range(len(rules))
    rules["kind"] = [kind(a, c) for a, c in zip(rules.antecedent, rules.consequent)]
    catalog = sorted(s for s in types if s in m.pop)
    return m, sp, rules, types, catalog


def lists_from_triples(triples, rules, students, pop, k=K):
    info = rules.set_index("rid")[["confidence", "lift", "tier"]].to_dict("index")
    by_s = defaultdict(list)
    for s, rid, r in triples:
        by_s[s].append((rid, r))
    out = {}
    for s in students:
        cand = {}
        for rid, r in by_s[s]:
            ri = info[rid]
            if ri["tier"] == 3:
                key = (3, ri["confidence"], ri["lift"], 0, 0)
                if r not in cand or key > cand[r]:
                    cand[r] = key
        if len(cand) < k:
            for rid, r in by_s[s]:
                ri = info[rid]
                if ri["tier"] == 1:
                    key = (1, ri["confidence"], ri["lift"], 0, pop[r])
                    if r not in cand or key > cand[r]:
                        cand[r] = key
        items = sorted(cand, key=lambda i: (cand[i], -int(i.split("_")[1])), reverse=True)
        out[s] = items[:k]
    return out


def real(pres, n_students):
    m, sp, rules, types, catalog = model_for(pres)
    students = {f"student_{s}": sorted(v) for s, v in list(sorted(sp.test_input.items()))[:int(n_students)]}
    # subset that the OWL reasoners can process: per kind, the rules with the highest confidence;
    # class consequents restricted to classes with at most 20 catalog members
    mem = members_of(types, catalog)
    import numpy as np
    small = rules[rules.kind.isin(["RC", "CC"]).values & np.array([len(mem[c]) <= 20 if is_cls(c) else True for c in rules.consequent])]
    sub = pd.concat([rules[rules.kind == "RR"].nlargest(30, "confidence"),
                     rules[rules.kind == "CR"].nlargest(20, "confidence"),
                     small[small.kind == "RC"].nlargest(10, "confidence"),
                     small[small.kind == "CC"].nlargest(5, "confidence")])
    ref = reference(sub, students, types, catalog)
    print(pres, "subset", sub.kind.value_counts().to_dict(), "students", len(students), "ref triples", len(ref))
    rows = []
    for e in ENGINES:
        tr, el = run_engine(e, sub, students, types, catalog)
        rows.append(dict(presentation=pres, engine=e, n_rules=len(sub), n_students=len(students),
                         rules_by_kind=json.dumps(sub.kind.value_counts().to_dict()),
                         n_triples_ref=len(ref), n_triples=None if tr is None else len(tr),
                         identical=tr == ref, seconds=el))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/real_{pres}.csv", index=False)


def run_oxigraph_two_stage(rules, students, types, catalog, k=K):
    """Stage 1: resource-consequent rules (RR, CR) for all students. Stage 2: class-consequent
    rules (RC, CC) only for the students with fewer than K stage-1 candidates (section 6.4)."""
    t = time.time()
    r1 = rules[rules.kind.isin(["RR", "CR"])]
    tr1, _ = run_oxigraph(r1, students, types, catalog, set(types))
    n1 = defaultdict(set)
    for s, rid, r in tr1:
        n1[s].add(r)
    short = {s: v for s, v in students.items() if len(n1[s]) < k}
    r2 = rules[rules.kind.isin(["RC", "CC"])]
    tr2 = set()
    if short and len(r2):
        tr2, _ = run_oxigraph(r2, short, types, catalog, set(types))
    return tr1 | tr2, short, time.time() - t


def lists(only=None, setting_only=None, out="lists_oxigraph.csv"):
    from run_eval_presets import PRES
    rows = []
    for setting in ("complete", "cutoff_limited"):
        if setting_only and setting != setting_only:
            continue
        for pres in PRES:
            if only and pres[:3] not in only:
                continue
            m, sp, rules, types, catalog = model_for(pres, 60, setting)
            students = {s: sorted(v) for s, v in sp.test_input.items()}
            tr, short, el = run_oxigraph_two_stage(rules, students, types, catalog)
            ref = reference(rules[rules.kind.isin(["RR", "CR"])], students, types, catalog) | \
                reference(rules[rules.kind.isin(["RC", "CC"])], short, types, catalog)
            ox_lists = lists_from_triples(tr, rules, students, m.pop)
            fw = {s: m.recommend(set(v), K, 60) for s, v in students.items()}
            same = sum(ox_lists[s] == fw[s] for s in students)
            rows.append(dict(setting=setting, presentation=pres, n_rules=len(rules),
                             **{f"n_{k}": int((rules.kind == k).sum()) for k in ("RR", "CR", "RC", "CC")},
                             n_students=len(students), n_stage2_students=len(short),
                             triples_identical=tr == ref, n_triples=len(tr),
                             lists_identical=same / len(students), oxigraph_seconds=round(el, 2)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/{out}", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "_one":
        one(sys.argv[2])
    elif cmd == "suite":
        suite()
    elif cmd == "real":
        real(sys.argv[2], sys.argv[3])
    elif cmd == "lists":
        lists()
    elif cmd == "lists_part2":
        lists(only={"EEE", "GGG"}, setting_only="cutoff_limited", out="lists_oxigraph_part2.csv")
