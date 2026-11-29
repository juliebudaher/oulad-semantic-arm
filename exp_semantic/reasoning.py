"""The same pruned rule set implemented as (i) OWL DL classes + closure axioms
(HermiT, Pellet), (ii) SWRL (Pellet), (iii) SHACL-AF SPARQL rules (pySHACL),
(iv) SPARQL INSERT (rdflib, Oxigraph). Each run happens in a fresh subprocess so that
wall time and peak RSS (Python + Java child) are measured cleanly.

usage: python reasoning.py prepare PRES...        -> reasoning/data_PRES.pkl
       python reasoning.py run APPROACH PRES N    -> reasoning/out_APPROACH_PRES_N.json
       python reasoning.py bench PRES...          -> reasoning/bench.csv
"""
from __future__ import annotations

import json
import os
import pickle
import resource
import subprocess
import sys
import time

import pandas as pd

OUT = "./exp_semantic/reasoning"
NS = "https://w3id.org/oulad-edu#"
APPROACHES = ["sparql_oxigraph", "sparql_rdflib", "shacl_pyshacl", "owl_hermit", "owl_pellet", "swrl_pellet"]
SIZES = [100, 500, "all"]
TIMEOUT = 300   # seconds


def prepare(pres):
    import oulad_pipeline as op
    import semrec
    from ontology import site_types
    df = op.load_oulad(f"./exp_semantic/cache/{pres}", [pres])
    sp = op.build_split(df, "site", 60, outcome_filter="success", seed=42)
    types, week = site_types(pres)
    m = semrec.SemanticModel(sp.train, types, week, dict(min_support=0.05, min_conf=0.7, min_lift=1.2))
    rules = m.specific.sort_values(["confidence", "lift", "antecedent", "consequent"],
                                   ascending=[False, False, True, True]).reset_index(drop=True)
    data = dict(pres=pres, rules=rules[["antecedent", "consequent", "support", "confidence", "lift"]],
                students={s: sorted(i) for s, i in sp.test_input.items()}, types=types)
    pickle.dump(data, open(f"{OUT}/data_{pres}.pkl", "wb"))
    print(pres, "rules", len(rules), "students", len(data["students"]))


def reference(rules, students):
    out = {}
    for s, items in students.items():
        it = set(items)
        rec = {c for a, c in zip(rules.antecedent, rules.consequent) if a in it and c not in it}
        out[s] = sorted(rec)
    return out


def subset(data, n):
    r = data["rules"]
    return r if n == "all" else r.head(int(n))


# ---------------------------------------------------------------------------
def data_graph(data, rules):
    from rdflib import Graph, Namespace, RDF, Literal
    from ontology import class_name
    E = Namespace(NS)
    g = Graph()
    for s, items in data["students"].items():
        g.add((E[s], RDF.type, E.Student))
        for i in items:
            g.add((E[s], E.usedResource, E[i]))
    for site, t in data["types"].items():
        g.add((E[site], RDF.type, E[class_name(t)]))
    return g


def sparql_values_query(rules, insert=True):
    vals = " ".join(f"(edu:{a} edu:{c})" for a, c in zip(rules.antecedent, rules.consequent))
    head = "INSERT { ?s edu:recommendedResource ?c }" if insert else "CONSTRUCT { ?s edu:recommendedResource ?c }"
    return (f"PREFIX edu: <{NS}>\n{head}\nWHERE {{\n  VALUES (?a ?c) {{ {vals} }}\n"
            "  ?s a edu:Student ; edu:usedResource ?a .\n"
            "  FILTER NOT EXISTS { ?s edu:usedResource ?c }   # closed-world check\n}")


def read_recs(pairs, students):
    out = {s: set() for s in students}
    for s, c in pairs:
        s = s.split("#")[-1].rstrip(">")
        c = c.split("#")[-1].rstrip(">")
        if s in out:
            out[s].add(c)
    return {s: sorted(v) for s, v in out.items()}


def run_sparql_rdflib(data, rules):
    from rdflib import Namespace
    E = Namespace(NS)
    g = data_graph(data, rules)
    t = time.time()
    g.update(sparql_values_query(rules))
    return read_recs([(str(s), str(o)) for s, o in g.subject_objects(E.recommendedResource)], data["students"]), time.time() - t


def run_sparql_oxigraph(data, rules):
    import pyoxigraph as ox
    st = ox.Store()
    g = data_graph(data, rules)
    st.bulk_load(g.serialize(format="nt").encode(), format=ox.RdfFormat.N_TRIPLES)
    t = time.time()
    st.update(sparql_values_query(rules))
    pairs = [(q.subject.value, q.object.value) for q in
             st.quads_for_pattern(None, ox.NamedNode(NS + "recommendedResource"), None)]
    return read_recs(pairs, data["students"]), time.time() - t


def shacl_shapes(rules):
    lines = [f"@prefix edu: <{NS}> .", "@prefix sh: <http://www.w3.org/ns/shacl#> .",
             "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", "",
             "edu:RecommendationShape a sh:NodeShape ;", "  sh:targetClass edu:Student ;"]
    rl = []
    for i, (a, c, cf, lf) in enumerate(zip(rules.antecedent, rules.consequent, rules.confidence, rules.lift)):
        rl.append(f"""  sh:rule [ a sh:SPARQLRule ; sh:order {i} ;
      edu:ruleConfidence "{cf:.4f}"^^xsd:decimal ; edu:ruleLift "{lf:.4f}"^^xsd:decimal ;
      sh:construct \"\"\"PREFIX edu: <{NS}>
CONSTRUCT {{ $this edu:recommendedResource edu:{c} }}
WHERE {{ $this edu:usedResource edu:{a} .
        FILTER NOT EXISTS {{ $this edu:usedResource edu:{c} }} }}\"\"\" ]""")
    lines.append(" ;\n".join(rl) + " .")
    lines += ["", "# closed-world validation: a recommendation must never be an already used resource",
              "edu:ClosedWorldShape a sh:NodeShape ; sh:targetClass edu:Student ;",
              "  sh:property [ sh:path edu:recommendedResource ; sh:disjoint edu:usedResource ] ."]
    return "\n".join(lines)


def run_shacl(data, rules):
    import pyshacl
    from rdflib import Graph, Namespace
    E = Namespace(NS)
    g = data_graph(data, rules)
    sh = Graph().parse(data=shacl_shapes(rules), format="turtle")
    t = time.time()
    conforms, _, _ = pyshacl.validate(g, shacl_graph=sh, advanced=True, inplace=True, iterate_rules=False)
    el = time.time() - t
    recs = read_recs([(str(s), str(o)) for s, o in g.subject_objects(E.recommendedResource)], data["students"])
    return recs, el, {"shacl_conforms": bool(conforms)}


def build_owl(data, rules, swrl=False):
    from owlready2 import (AllDifferent, AnnotationProperty, ObjectProperty, OneOf, Not, Thing,
                           get_ontology, Imp)
    from ontology import class_name, SUPERCLASS
    onto = get_ontology(NS.rstrip("#"))
    with onto:
        class Student(Thing): pass
        class LearningResource(Thing): pass
        sup = {s: type(s, (LearningResource,), {}) for s in set(SUPERCLASS.values())}
        typ = {t: type(class_name(t), (sup[s],), {}) for t, s in SUPERCLASS.items()}
        class usedResource(ObjectProperty):
            domain = [Student]; range = [LearningResource]
        class ruleConfidence(AnnotationProperty): pass
        class ruleLift(AnnotationProperty): pass
        class Recommendation(Thing): pass
        used = set(rules.antecedent) | set(rules.consequent)
        for items in data["students"].values():
            used |= set(items)
        res = {i: typ[data["types"][i]](i) for i in sorted(used)}
        AllDifferent(list(res.values()))           # unique name assumption for resources
        for s, items in data["students"].items():
            st = Student(s)
            st.usedResource = [res[i] for i in items]
            # closure axiom: the student used ONLY these resources
            st.is_a.append(usedResource.only(OneOf([res[i] for i in items])) if items else usedResource.only(Thing))
        rec_cls = {}
        for c in sorted(set(rules.consequent)):
            rec_cls[c] = type(f"Recommend_{c}", (Recommendation,), {})
            if swrl:
                nu = type(f"NotUsed_{c}", (Thing,), {})
                nu.equivalent_to = [Not(usedResource.value(res[c]))]
        for i, (a, c, cf, lf) in enumerate(zip(rules.antecedent, rules.consequent, rules.confidence, rules.lift)):
            if swrl:
                r = Imp()
                r.set_as_rule(f"Student(?s), usedResource(?s, {a}), NotUsed_{c}(?s) -> Recommend_{c}(?s)")
            else:
                R = type(f"Rule{i}_{a}_to_{c}", (rec_cls[c],), {})
                R.equivalent_to = [Student & usedResource.value(res[a]) & Not(usedResource.value(res[c]))]
                R.ruleConfidence = [float(round(cf, 4))]
                R.ruleLift = [float(round(lf, 4))]
    return onto, rec_cls


def run_owl(data, rules, reasoner, swrl=False):
    import owlready2
    owlready2.reasoning.JAVA_MEMORY = 4000
    # owlready2 0.51 bundles a Jena build compiled for Java 25 (class file 69); Java 21 is
    # installed, so Pellet uses the jars shipped with owlready2 0.47 (same Pellet 2.3.1).
    pj = "./exp_semantic/pellet_java21"
    owlready2.reasoning._PELLET_CLASSPATH = os.pathsep.join(
        os.path.join(pj, p) for p in os.listdir(pj) if p.endswith(".jar"))
    onto, rec_cls = build_owl(data, rules, swrl)
    t = time.time()
    with onto:
        if reasoner == "hermit":
            owlready2.sync_reasoner_hermit(onto, infer_property_values=False, debug=0)
        else:
            owlready2.sync_reasoner_pellet(onto, infer_property_values=False, debug=0)
    el = time.time() - t
    out = {s: [] for s in data["students"]}
    for c, C in rec_cls.items():
        for ind in C.instances():
            if ind.name in out:
                out[ind.name].append(c)
    return {s: sorted(v) for s, v in out.items()}, el


def run(approach, pres, n):
    data = pickle.load(open(f"{OUT}/data_{pres}.pkl", "rb"))
    rules = subset(data, n)
    t0 = time.time()
    extra = {}
    if approach == "sparql_rdflib":
        recs, el = run_sparql_rdflib(data, rules)
    elif approach == "sparql_oxigraph":
        recs, el = run_sparql_oxigraph(data, rules)
    elif approach == "shacl_pyshacl":
        recs, el, extra = run_shacl(data, rules)
    elif approach == "owl_hermit":
        recs, el = run_owl(data, rules, "hermit")
    elif approach == "owl_pellet":
        recs, el = run_owl(data, rules, "pellet")
    elif approach == "swrl_pellet":
        recs, el = run_owl(data, rules, "pellet", swrl=True)
    total = time.time() - t0
    ref = reference(rules, data["students"])
    agree = sum(recs.get(s) == ref[s] for s in ref) / len(ref)
    pairs_ref = {(s, c) for s, v in ref.items() for c in v}
    pairs = {(s, c) for s, v in recs.items() for c in v}
    res = dict(approach=approach, presentation=pres, n_rules=len(rules), n_students=len(data["students"]),
               reasoning_seconds=round(el, 3), total_seconds=round(total, 3),
               agreement_students=round(agree, 4), n_pairs=len(pairs), n_pairs_reference=len(pairs_ref),
               pair_jaccard=round(len(pairs & pairs_ref) / max(1, len(pairs | pairs_ref)), 4), **extra)
    json.dump({"result": res, "recs": recs}, open(f"{OUT}/out_{approach}_{pres}_{n}.json", "w"))
    print(json.dumps(res))


def bench(pres_list):
    rows = []
    path = f"{OUT}/bench.csv"
    failed_at = {}   # approach -> smallest n_rules that failed; skip >= that on larger presentations
    for pres in pres_list:
        data = pickle.load(open(f"{OUT}/data_{pres}.pkl", "rb"))
        nall = len(data["rules"])
        for approach in APPROACHES:
            timed_out = False
            for n in SIZES:
                if n != "all" and int(n) >= nall:
                    continue
                nn = nall if n == "all" else int(n)
                if timed_out or nn >= failed_at.get(approach, 10 ** 9):
                    rows.append(dict(approach=approach, presentation=pres, n_rules=nall if n == "all" else n,
                                     n_students=len(data["students"]), status="skipped_after_timeout"))
                    continue
                cmd = ["prlimit", f"--as={7 * 1024 ** 3}", sys.executable, __file__, "run", approach, pres, str(n)]
                cmd = [sys.executable, "-c",
                       "import resource,subprocess,sys,time,json;"
                       "t=time.time();"
                       f"p=subprocess.run({[sys.executable, __file__, 'run', approach, pres, str(n)]!r},capture_output=True,text=True,timeout={TIMEOUT});"
                       "ru=resource.getrusage(resource.RUSAGE_CHILDREN);"
                       "print(json.dumps({'rc':p.returncode,'wall':time.time()-t,'maxrss_mb':ru.ru_maxrss/1024,'out':p.stdout[-3000:],'err':p.stderr[-1500:]}))"]
                t = time.time()
                try:
                    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT + 30)
                    info = json.loads(pr.stdout.strip().splitlines()[-1])
                except subprocess.TimeoutExpired:
                    info = {"rc": "timeout"}
                except Exception as e:      # the inner TimeoutExpired propagates as non-JSON output
                    info = {"rc": "timeout" if time.time() - t >= TIMEOUT else f"error {e}"}
                row = dict(approach=approach, presentation=pres, n_rules=nall if n == "all" else n,
                           n_students=len(data["students"]))
                if info.get("rc") == 0:
                    res = json.loads(info["out"].strip().splitlines()[-1])
                    row.update(res, status="ok", wall_seconds_process=round(info["wall"], 2),
                               peak_rss_mb=round(info["maxrss_mb"], 1))
                else:
                    row["status"] = "timeout" if info.get("rc") == "timeout" else f"error rc={info.get('rc')}"
                    row["error"] = (info.get("err") or "")[-400:]
                    timed_out = True
                    failed_at[approach] = min(failed_at.get(approach, 10 ** 9), nn)
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "prepare":
        for p in sys.argv[2:]:
            prepare(p)
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "bench":
        bench(sys.argv[2:])
