"""Additional benchmark measurements on the same workloads as the
controlled benchmark (AAA_2013J, cutoff 60, top-N rules, first S students of the fixed permutation).
  python_direct  : the direct Python implementation of the rules (dictionary lookups)
  shacl_batched  : ONE SHACL SPARQL rule whose body contains all the pairs in a VALUES clause
                   (same batching as the SPARQL update), to separate batching from the language
  owl_*_norules  : OWL reasoning with the same students, closure axioms and resources but no rule,
                   which measures the fixed cost (JVM start, file exchange, consistency checking)
  shacl_pyshacl, owl_pellet (calibration): one cell re-run to check that this machine and session
                   give times comparable with the original benchmark
One run = one fresh process:  taskset -c 0 python bench_extra.py run APPROACH N S REP
Driver:                       taskset -c 0 python bench_extra.py drive
"""
import json, os, pickle, subprocess, sys, time
import reasoning as R

PRES = "AAA_2013J"
OUTCSV = "./exp_bench/bench_extra.csv"


def workload(n, s):
    d = pickle.load(open(f"data/data_{PRES}.pkl", "rb"))
    rules = d["rules"] if n == "all" else d["rules"].head(int(n))
    order = d["order"] if s == "all" else d["order"][:int(s)]
    return dict(students={k: d["pool"][k] for k in order}, types=d["types"]), rules


def shacl_batched_shapes(rules):
    vals = " ".join(f"(edu:{a} edu:{c})" for a, c in zip(rules.antecedent, rules.consequent))
    return f"""@prefix edu: <{R.NS}> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
edu:RecommendationShape a sh:NodeShape ; sh:targetClass edu:Student ;
  sh:rule [ a sh:SPARQLRule ; sh:construct \"\"\"PREFIX edu: <{R.NS}>
CONSTRUCT {{ $this edu:recommendedResource ?c }}
WHERE {{ VALUES (?a ?c) {{ {vals} }}
        $this edu:usedResource ?a .
        FILTER NOT EXISTS {{ $this edu:usedResource ?c }} }}\"\"\" ] ."""


def one(approach, n, s, rep):
    data, rules = workload(n, s)
    if approach.endswith("_norules"):
        rules = rules.head(0)
    t = time.perf_counter()
    if approach == "python_direct":
        t_load = 0.0
        t = time.perf_counter()
        recs = R.reference(rules, data["students"])
    elif approach in ("shacl_batched", "shacl_pyshacl"):
        import pyshacl
        from rdflib import Graph, Namespace
        E = Namespace(R.NS)
        g = R.data_graph(data, rules)
        sh = Graph().parse(data=shacl_batched_shapes(rules) if approach == "shacl_batched"
                           else R.shacl_shapes(rules), format="turtle")
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        pyshacl.validate(g, shacl_graph=sh, advanced=True, inplace=True, iterate_rules=False)
        recs = R.read_recs([(str(a), str(b)) for a, b in g.subject_objects(E.recommendedResource)],
                           data["students"])
    else:
        import owlready2
        owlready2.reasoning.JAVA_MEMORY = 4000
        pj = "./exp_semantic/pellet_java21"
        owlready2.reasoning._PELLET_CLASSPATH = os.pathsep.join(
            os.path.join(pj, p) for p in os.listdir(pj) if p.endswith(".jar"))
        onto, rec_cls = R.build_owl(data, rules, False)
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        with onto:
            if "hermit" in approach:
                owlready2.sync_reasoner_hermit(onto, infer_property_values=False, debug=0)
            else:
                owlready2.sync_reasoner_pellet(onto, infer_property_values=False, debug=0)
        out = {k: [] for k in data["students"]}
        for c, C in rec_cls.items():
            for ind in C.instances():
                if ind.name in out:
                    out[ind.name].append(c)
        recs = {k: sorted(v) for k, v in out.items()}
    t_reason = time.perf_counter() - t
    ref = R.reference(rules, data["students"])
    eq = {(a, c) for a, v in recs.items() for c in v} == {(a, c) for a, v in ref.items() for c in v}
    print("RESULT " + json.dumps(dict(approach=approach, N=n, S=s, rep=int(rep), n_rules=len(rules),
                                      load_s=round(t_load, 5), reasoning_s=round(t_reason, 6),
                                      equal_python_ref=eq)), flush=True)


def drive():
    import pandas as pd
    grid = []
    for s, ns in ((50, [50, 100, 250, 500, 1000, "all"]), (200, [50, 100, 250, 500, 1000, "all"])):
        for n in ns:
            grid.append(("python_direct", n, s, 5))
    for s, ns in ((50, [50, 100, 250, 500, 1000, "all"]), (200, [50, 100, 250, 500, 1000, "all"])):
        for n in ns:
            grid.append(("shacl_batched", n, s, 3))
    for s in (50, 200):
        grid += [("owl_hermit_norules", 0, s, 3), ("owl_pellet_norules", 0, s, 3)]
    grid += [("shacl_pyshacl", 50, 50, 3), ("owl_pellet", 50, 50, 3)]
    rows = pd.read_csv(OUTCSV).to_dict("records") if os.path.exists(OUTCSV) else []
    done = {(r["approach"], str(r["N"]), str(r["S"]), int(r["rep"])) for r in rows}
    skip = set()
    for appr, n, s, reps in grid:
        if (appr, s) in skip:
            continue
        for rep in range(reps):
            if (appr, str(n), str(s), rep) in done:
                continue
            try:
                r = subprocess.run(["taskset", "-c", "0", sys.executable, __file__, "run", appr, str(n), str(s), str(rep)],
                                   capture_output=True, text=True, timeout=300)
                line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
                row = json.loads(line[0][7:]) if line else dict(approach=appr, N=n, S=s, rep=rep, error=r.stderr[-300:])
            except subprocess.TimeoutExpired:
                row = dict(approach=appr, N=n, S=s, rep=rep, timeout=True)
                skip.add((appr, s))
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(OUTCSV, index=False)
            if row.get("timeout"):
                break


if __name__ == "__main__":
    if sys.argv[1] == "run":
        one(*sys.argv[2:6])
    else:
        drive()
