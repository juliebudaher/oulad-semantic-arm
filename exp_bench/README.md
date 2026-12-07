# Controlled reasoning benchmark (Sections 7.3 and 8.3)

The same mined rules are executed with OWL DL (HermiT and Pellet, with closure axioms), SWRL (Pellet), SHACL-AF (pySHACL) and
SPARQL Update (rdflib and Oxigraph) under identical workloads. A rule a ⇒ c adds c to the recommendations of every student who
used a and did not use c (closed world). `reasoning.py` contains the four implementations.

## Workloads

- Rules: selected setting at cutoff 60 (rules of successful students, support 0.05, confidence 0.7, no lift threshold,
  ontology-guided pruning); the 6634 pruned rules from resource to resource of AAA_2013J. The N rules with the highest
  confidence are used.
- Students: the first S students of one fixed permutation (seed 2026) of the students of the presentation, with their
  learning resources used before the cutoff, so that the samples are nested.
- Executed grid: for S = 50, all six configurations with N in {50, 100, 250, 500}; for S = 200, all six configurations with
  N = 50, and the two SPARQL configurations with N in {100, 250, 500, 1000, all}.

## Commands (from the root of the repository)

```
python exp_bench/prepare.py                                   # fixed rule sets and student permutations -> exp_bench/data/
taskset -c 1 python exp_bench/driver.py <deadline_epoch>      # main grid; each run is a fresh process on CPU 1
taskset -c 1 python exp_bench/driver_ext.py <deadline_epoch>  # SPARQL configurations with 200 students and more rules
taskset -c 1 python exp_bench/summarize.py                    # bench_summary.csv, timeout_rates.csv, bench_scaling.png
taskset -c 0 python exp_bench/bench_extra.py drive            # additional measurements (below)
```

## Measures

- `load_s`: construction of the graph or ontology; `reasoning_s`: reasoning call and reading of the inferred pairs. For
  owlready2, this includes writing the ontology to a file, starting the Java virtual machine and parsing the result.
- Peak memory of the Python process and all its children (including the Java reasoner), sampled every 0.2 s with psutil.
- Agreement of the inferred (student, resource) pairs with the Oxigraph run of the same workload and with a direct Python
  implementation of the rules.
- Timeout: 300 seconds. After a timeout, the larger workloads of the same configuration are recorded as not executed.
- Repetitions: 3 per workload (5 for Oxigraph); workloads whose first run exceeded 200 s were run once, and those whose second
  run exceeded 100 s twice (HermiT 500 × 50, HermiT 50 × 200, SWRL 100 × 50).

Additional measurements (`bench_extra.py`, `bench_extra.csv`), on the same workloads and a dedicated CPU core: the direct
Python implementation, a single batched SHACL rule containing all the pairs in a VALUES clause, the OWL reasoners without any
rule (fixed cost), and repeated runs of per-rule SHACL and Pellet with 50 rules and 50 students for calibration.

## Environment

2 vCPUs (Intel Xeon @ 2.10 GHz), 8 GB of memory, Linux. Python 3.13, OpenJDK 21, owlready2 0.51 (Java memory 4000 MB, HermiT
bundled), Pellet 2.3.1 (jar files of owlready2 0.47, see the main README), pySHACL 0.40, rdflib 7.6, pyoxigraph 0.5, psutil.

## Files

| File | Content |
|---|---|
| `prepare.py`, `bench.py`, `driver.py`, `driver_ext.py`, `summarize.py`, `bench_extra.py` | Workloads, single run, drivers, summary, additional measurements |
| `bench_controlled.csv` | One row per run, with agreement against Oxigraph |
| `bench_summary.csv` | Per configuration × N × S: median, interquartile range, minimum, maximum and coefficient of variation of the reasoning time, median load time, median peak memory, number of runs and timeouts |
| `timeout_rates.csv` | Runs, timeouts and timeout rate per configuration |
| `bench_extra.csv` | Additional measurements |

## Limitations

- The timed benchmark covers one presentation (AAA_2013J) and the rules from resource to resource; the agreement of all rule
  kinds is verified in `exp_robustness/`.
- Peak memory is sampled every 0.2 s and may miss very short peaks.
