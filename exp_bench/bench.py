"""Controlled reasoning benchmark. One run = one fresh process:
    taskset -c 1 python bench.py run APPROACH PRES N S REP
Loads data/data_PRES.pkl, takes the top-N rules by confidence and the first S students of
the fixed permutation, builds the approach-specific input (load phase, timed separately),
runs reasoning (timed), writes out/APPROACH_PRES_N_S_REP.json with the inferred pairs.
Semantics are identical to ./exp_semantic/reasoning.py (code reused verbatim):
rule a => c adds c to recommendedResource of every student who used a and did not use c."""
import gzip, json, os, pickle, sys, time
import reasoning as R          # copy of the previous benchmark code (data_graph, shacl_shapes, build_owl, ...)

def workload(pres, n, s):
    d = pickle.load(open(f"data/data_{pres}.pkl", "rb"))
    rules = d["rules"] if n == "all" else d["rules"].head(int(n))
    order = d["order"] if s == "all" else d["order"][:int(s)]
    data = dict(students={k: d["pool"][k] for k in order}, types=d["types"])
    return data, rules

def pairs_of(recs):
    return sorted((s, c) for s, v in recs.items() for c in v)

def main(approach, pres, n, s, rep):
    t0 = time.perf_counter()
    data, rules = workload(pres, n, s)
    t_wl = time.perf_counter() - t0
    extra = {}
    if approach in ("sparql_rdflib", "sparql_oxigraph", "shacl_pyshacl"):
        from rdflib import Graph, Namespace
        E = Namespace(R.NS)
        t = time.perf_counter()
        g = R.data_graph(data, rules)
        if approach == "sparql_oxigraph":
            import pyoxigraph as ox
            st = ox.Store(); st.bulk_load(g.serialize(format="nt").encode(), format=ox.RdfFormat.N_TRIPLES)
            q = R.sparql_values_query(rules)
        elif approach == "sparql_rdflib":
            q = R.sparql_values_query(rules)
        else:
            import pyshacl
            sh = Graph().parse(data=R.shacl_shapes(rules), format="turtle")
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        if approach == "sparql_oxigraph":
            st.update(q)
            pr = [(x.subject.value, x.object.value) for x in
                  st.quads_for_pattern(None, ox.NamedNode(R.NS + "recommendedResource"), None)]
        elif approach == "sparql_rdflib":
            g.update(q)
            pr = [(str(a), str(b)) for a, b in g.subject_objects(E.recommendedResource)]
        else:
            conforms, _, _ = pyshacl.validate(g, shacl_graph=sh, advanced=True, inplace=True, iterate_rules=False)
            pr = [(str(a), str(b)) for a, b in g.subject_objects(E.recommendedResource)]
            extra["shacl_conforms"] = bool(conforms)
        t_reason = time.perf_counter() - t
        recs = R.read_recs(pr, data["students"])
    else:
        import owlready2
        owlready2.reasoning.JAVA_MEMORY = 4000
        pj = "./exp_semantic/pellet_java21"
        owlready2.reasoning._PELLET_CLASSPATH = os.pathsep.join(
            os.path.join(pj, p) for p in os.listdir(pj) if p.endswith(".jar"))
        swrl = approach == "swrl_pellet"
        t = time.perf_counter()
        onto, rec_cls = R.build_owl(data, rules, swrl)
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        with onto:
            if approach == "owl_hermit":
                owlready2.sync_reasoner_hermit(onto, infer_property_values=False, debug=0)
            else:
                owlready2.sync_reasoner_pellet(onto, infer_property_values=False, debug=0)
        out = {k: [] for k in data["students"]}
        for c, C in rec_cls.items():
            for ind in C.instances():
                if ind.name in out:
                    out[ind.name].append(c)
        t_reason = time.perf_counter() - t
        recs = {k: sorted(v) for k, v in out.items()}
    ref = R.reference(rules, data["students"])      # pure-Python check of the same semantics
    P, Rf = set(pairs_of(recs)), set(pairs_of(ref))
    res = dict(approach=approach, presentation=pres, N=n, S=s, rep=int(rep), n_rules=len(rules),
               n_students=len(data["students"]), workload_s=round(t_wl, 4), load_s=round(t_load, 4),
               reasoning_s=round(t_reason, 4), n_pairs=len(P), n_pairs_python_ref=len(Rf),
               equal_python_ref=P == Rf, **extra)
    with gzip.open(f"out/{approach}_{pres}_{n}_{s}_{rep}.json.gz", "wt") as f:
        json.dump(pairs_of(recs), f)
    print("RESULT " + json.dumps(res), flush=True)

if __name__ == "__main__":
    main(*sys.argv[2:7])
