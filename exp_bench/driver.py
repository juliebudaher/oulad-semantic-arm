"""Benchmark driver. Launched as `taskset -c 1 python driver.py DEADLINE_EPOCH`; every run is a
fresh `taskset -c 1 python bench.py run ...` subprocess. Peak memory = max over time of the summed
RSS of the whole process tree (Python + the Java child of owlready2), sampled every 0.2 s with psutil;
ru_maxrss (largest single process, from wait4) is recorded too. Timeout 300 s (tree killed)."""
import csv, json, os, sys, time, pickle
import psutil
TIMEOUT, DEADLINE = 300, float(sys.argv[1])
APPS = ["sparql_oxigraph", "sparql_rdflib", "shacl_pyshacl", "owl_pellet", "owl_hermit", "swrl_pellet"]
SLOW = {"shacl_pyshacl", "owl_pellet", "owl_hermit", "swrl_pellet"}
NS_ = [50, 100, 250, 500, 1000, "all"]
PRES = ["AAA_2013J", "DDD_2013J", "BBB_2014J"]
size = {p: (lambda d: (len(d["rules"]), len(d["order"])))(pickle.load(open(f"data/data_{p}.pkl", "rb"))) for p in PRES}
def num(p, n, s): return (size[p][0] if n == "all" else n, size[p][1] if s == "all" else s)

plan = []   # (pres, approach, N, S) in priority order
def add(pres, apps, Ns, Ss):
    for s in Ss:
        for n in Ns:
            for a in apps:
                if (pres, a, n, s) not in plan: plan.append((pres, a, n, s))
add("AAA_2013J", APPS, [50, 100, 250, 500], [50, 200])                       # P1
for p in ["DDD_2013J", "BBB_2014J"]:                                          # P2
    add(p, ["sparql_oxigraph", "sparql_rdflib"], [50, 100, 250, 500], [50, 200])
    add(p, APPS, [50, 100], [50])
for p in PRES: add(p, APPS, [50, 100, 250, 500, 1000, "all"], [50, 200])      # P3
for p in PRES: add(p, APPS, NS_, ["all"])                                     # P4

failed = {}     # (pres, approach) -> list of (n_rules, n_students) that timed out
fields = ["approach", "presentation", "N", "S", "n_rules", "n_students", "rep", "status", "workload_s", "load_s",
          "reasoning_s", "process_wall_s", "peak_rss_tree_mb", "max_rss_single_proc_mb", "n_pairs",
          "n_pairs_python_ref", "equal_python_ref", "shacl_conforms", "note"]
fh = open("bench_controlled.csv", "a", newline=""); w = csv.DictWriter(fh, fieldnames=fields)
if fh.tell() == 0: w.writeheader()

def one(p, a, n, s, rep):
    cmd = ["taskset", "-c", "1", sys.executable, "bench.py", "run", a, p, str(n), str(s), str(rep)]
    t0 = time.perf_counter(); pr = psutil.Popen(cmd, stdout=open(f"logs/{a}_{p}_{n}_{s}_{rep}.log", "w"), stderr=-2)
    peak, status = 0, None
    while True:
        try:
            procs = [pr] + pr.children(recursive=True)
            peak = max(peak, sum(q.memory_info().rss for q in procs if q.is_running()))
        except psutil.Error: pass
        if pr.poll() is not None: break
        if time.perf_counter() - t0 > TIMEOUT:
            for q in pr.children(recursive=True) + [pr]:
                try: q.kill()
                except psutil.Error: pass
            pr.wait(); status = "timeout"; break
        time.sleep(0.2)
    wall = time.perf_counter() - t0
    row = dict(approach=a, presentation=p, N=n, S=s, rep=rep, process_wall_s=round(wall, 3),
               peak_rss_tree_mb=round(peak / 2**20, 1), n_rules=num(p, n, s)[0], n_students=num(p, n, s)[1])
    if status is None:
        txt = open(f"logs/{a}_{p}_{n}_{s}_{rep}.log").read()
        lines = [l for l in txt.splitlines() if l.startswith("RESULT ")]
        if pr.returncode == 0 and lines:
            r = json.loads(lines[-1][7:]); r.pop("N"); r.pop("S"); row.update(r); status = "ok"
        else:
            status = f"error rc={pr.returncode}"; row["note"] = txt[-300:].replace("\n", " ")
    row["status"] = status
    w.writerow(row); fh.flush(); print(row, flush=True)
    return row

for (p, a, n, s) in plan:
    nr, ns = num(p, n, s)
    if time.time() > DEADLINE: print("deadline reached; stopping"); break
    if any(nr >= fr and ns >= fs for fr, fs in failed.get((p, a), [])):
        w.writerow(dict(approach=a, presentation=p, N=n, S=s, n_rules=nr, n_students=ns, rep="",
                        status="skipped_after_timeout", note="timed out at a smaller or equal (N,S)")); fh.flush(); continue
    reps = 5 if a == "sparql_oxigraph" else 3
    for rep in range(1, reps + 1):
        r = one(p, a, n, s, rep)
        if r["status"] != "ok":
            failed.setdefault((p, a), []).append((nr, ns)); break
        # adaptive repetitions: fewer repetitions for very slow cells
        if rep == 1 and a in SLOW and r["process_wall_s"] > 200: break
        if rep == 2 and a in SLOW and r["process_wall_s"] > 100: break
print("driver done", flush=True)
