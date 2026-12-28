"""Generalized rules: (1) batched verification of the presentations whose class-consequent expansion
exceeded the memory in the cutoff-limited setting; (2) controlled benchmark of the rule kinds with a class
(class -> resource, resource -> class, class -> class) in the six configurations.

usage: python gen_batched.py verify [BATCH]     # batched Oxigraph verification, 7 presentations
       python gen_batched.py bench              # six configurations, rule kinds with classes, AAA_2013J
"""
import sys, time, json, resource, pickle, subprocess
from collections import defaultdict
import pandas as pd
sys.path.insert(0, "./exp_robustness")
import gen_reasoning as G

OUT = G.OUT
MISSING = ["DDD_2013J", "DDD_2014B", "DDD_2014J", "FFF_2013B", "FFF_2013J", "FFF_2014B", "FFF_2014J"]


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def verify(batch=10):
    rows = []
    for pres in MISSING:
        t0 = time.time()
        m, sp, rules, types, catalog = G.model_for(pres, 60, "cutoff_limited")
        students = {s: sorted(v) for s, v in sp.test_input.items()}
        sids = sorted(students)
        n_tr = n_ref = same = n_short = 0
        ident = True
        ox_sec = 0.0
        max_batch_triples = 0
        for i in range(0, len(sids), batch):
            b = {s: students[s] for s in sids[i:i + batch]}
            tr, short, el = G.run_oxigraph_two_stage(rules, b, types, catalog)
            ox_sec += el
            ref = G.reference(rules[rules.kind.isin(["RR", "CR"])], b, types, catalog) | \
                G.reference(rules[rules.kind.isin(["RC", "CC"])], short, types, catalog)
            ident &= (tr == ref)
            n_tr += len(tr); n_ref += len(ref); n_short += len(short)
            max_batch_triples = max(max_batch_triples, len(tr))
            ox = G.lists_from_triples(tr, rules, b, m.pop)
            fw = {s: m.recommend(set(v), G.K, 60) for s, v in b.items()}
            same += sum(ox[s] == fw[s] for s in b)
            del tr, ref, ox
        rows.append(dict(setting="cutoff_limited", presentation=pres, batch_size=batch, n_rules=len(rules),
                         **{f"n_{k}": int((rules.kind == k).sum()) for k in ("RR", "CR", "RC", "CC")},
                         n_students=len(sids), n_stage2_students=n_short, triples_identical=ident,
                         n_triples=n_tr, max_triples_per_batch=max_batch_triples,
                         lists_identical=same / len(sids), oxigraph_seconds=round(ox_sec, 2),
                         total_seconds=round(time.time() - t0, 1), peak_rss_mb=round(peak_mb())))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/lists_oxigraph_batched.csv", index=False)


def run_engine_mem(name, rules, students, types, catalog, timeout=300):
    """Fresh process; peak memory of the process tree (incl. Java) sampled every 0.2 s."""
    import psutil
    sites = set(catalog) | {i for v in students.values() for i in v} | \
        {x for x in list(rules.antecedent) + list(rules.consequent) if not G.is_cls(x)}
    p = f"{OUT}/jobb.pkl"
    pickle.dump(dict(name=name, rules=rules, students=students, types=types, catalog=catalog, sites=sites),
                open(p, "wb"))
    t = time.time()
    pr = subprocess.Popen([sys.executable, G.__file__, "_one", p], stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(pr.pid); peak = 0
    while pr.poll() is None:
        try:
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss)
        except psutil.Error:
            pass
        if time.time() - t > timeout:
            for c in ps.children(recursive=True):
                c.kill()
            pr.kill(); pr.wait()
            return None, None, peak / 2**20, "timeout"
        time.sleep(0.2)
    if pr.returncode:
        return None, None, peak / 2**20, "error: " + pr.stderr.read()[-300:]
    d = pickle.load(open(p + ".out", "rb"))
    return d["triples"], d["seconds"], peak / 2**20, "ok"


def bench():
    m, sp, rules, types, catalog = G.model_for("AAA_2013J", 60, "complete")
    mem = G.members_of(types, catalog)
    students = {f"student_{s}": sorted(v) for s, v in list(sorted(sp.test_input.items()))[:50]}
    rows = []
    for k in ("RR", "CR", "RC", "CC"):
        for n in (10, 50):
            sub = rules[rules.kind == k].nlargest(n, "confidence")
            if len(sub) < n and n > 10:
                continue
            expanded = int(sum(len(mem[c]) if G.is_cls(c) else 1 for c in sub.consequent))
            t = time.time(); ref = G.reference(sub, students, types, catalog); py = time.time() - t
            base = dict(kind=k, n_rules=len(sub), n_students=len(students), owl_classes=expanded,
                        mean_class_size=round(expanded / len(sub), 1), n_triples_ref=len(ref))
            rows.append(dict(base, engine="python_reference", seconds=round(py, 4), peak_mb=None,
                             status="ok", identical=True))
            print(rows[-1], flush=True)
            for e in G.ENGINES:
                if any(r["engine"] == e and r["kind"] == k and r["status"] != "ok" for r in rows):
                    rows.append(dict(base, engine=e, seconds=None, peak_mb=None, status="not run", identical=None))
                    continue
                tr, el, pk, st = run_engine_mem(e, sub, students, types, catalog)
                rows.append(dict(base, engine=e, seconds=None if el is None else round(el, 4),
                                 peak_mb=round(pk), status=st, identical=None if tr is None else tr == ref))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(f"{OUT}/bench_generalized.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/bench_generalized.csv", index=False)


def bench_repeat(n_extra=2):
    """Execute twice more the configurations of bench() that finished within the time limit and report the median of the
    three executions; the first execution is the one of bench_generalized.csv."""
    first = pd.read_csv(f"{OUT}/bench_generalized.csv")
    ok = first[first.status == "ok"]
    m, sp, rules, types, catalog = G.model_for("AAA_2013J", 60, "complete")
    students = {f"student_{s}": sorted(v) for s, v in list(sorted(sp.test_input.items()))[:50]}
    rows = [dict(r, rep=1) for r in ok.to_dict("records")]
    for (k, n), grp in ok.groupby(["kind", "n_rules"], sort=False):
        sub = rules[rules.kind == k].nlargest(int(n), "confidence")
        base = grp.iloc[0][["kind", "n_rules", "n_students", "owl_classes", "mean_class_size", "n_triples_ref"]].to_dict()
        for rep in range(2, 2 + n_extra):
            t = time.time(); ref = G.reference(sub, students, types, catalog); py = time.time() - t
            assert len(ref) == base["n_triples_ref"], (k, n, len(ref))
            rows.append(dict(base, engine="python_reference", seconds=round(py, 4), peak_mb=None, status="ok",
                             identical=True, rep=rep))
            for e in grp.engine:
                if e == "python_reference":
                    continue
                tr, el, pk, st = run_engine_mem(e, sub, students, types, catalog)
                rows.append(dict(base, engine=e, seconds=None if el is None else round(el, 4), peak_mb=round(pk),
                                 status=st, identical=None if tr is None else tr == ref, rep=rep))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(f"{OUT}/bench_generalized_reps.csv", index=False)
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/bench_generalized_reps.csv", index=False)
    med = d.groupby(["kind", "n_rules", "engine"], sort=False).agg(
        runs=("seconds", "size"), median_seconds=("seconds", "median"), min_seconds=("seconds", "min"),
        max_seconds=("seconds", "max"), median_peak_mb=("peak_mb", "median"),
        all_ok=("status", lambda s: bool((s == "ok").all())),
        all_identical=("identical", lambda s: bool(s.all()))).reset_index()
    med.to_csv(f"{OUT}/bench_generalized_median.csv", index=False)
    print(med.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif sys.argv[1] == "bench":
        bench()
    elif sys.argv[1] == "repeat":
        bench_repeat()
