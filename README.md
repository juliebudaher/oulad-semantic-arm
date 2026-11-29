# Ontology-Enhanced Association Rule Mining for Explainable and Outcome-Aware Learning Recommendations

Code, ontology, mined rules and result files of the article by Julie Bu Daher and Mahmoud Skafi
(Department of Mathematics and Computer Science, Beirut Arab University), submitted to *Computers* (MDPI).
The article extends our INFUS 2025 paper (https://doi.org/10.1007/978-3-031-98565-2_20).

## Data
The experiments use the Open University Learning Analytics Dataset (OULAD; Kuzilek et al., *Scientific Data* 4, 170171, 2017,
https://doi.org/10.1038/sdata.2017.171), CC BY 4.0. It is not redistributed here. Download it from
https://analyse.kmi.open.ac.uk/open-dataset and place the seven CSV files in a folder `OULAD/` at the root of this repository.

## Layout
| Folder | Content | Section of the article |
|---|---|---|
| `oulad_recsys/` | Shared pipeline: loading, time-based split, metrics, popularity, item-kNN and plain ARM | 4, 8 |
| `exp_baselines/` | Baselines on the 22 presentations, sensitivity analysis, FP-Growth equivalence check | 9.1 |
| `exp_semantic/` | Ontology (`ontology/oulad_edu_tbox.ttl`), knowledge graph, semantic recommender (`semrec.py`), validation of the settings, code snippets of Appendix A (`snippets/`) | 5, 6, 7, 9.1 |
| `exp_comparison/` | Plain ARM under the same conditions, ablation of the selected setting, presentation-level statistics, availability of the recommended resources | 9.1 |
| `exp_chrono/` | Chronological and cutoff-limited evaluations, retrospective and cutoff-safe resource alignment | 8.2, 9.2 |
| `exp_robustness/` | Fallback baselines, training-only resource filter, verification of all rule kinds in the four rule languages, module-level statistics | 7.5, 9.1, 9.2, 9.3 |
| `exp_bench/` | Controlled reasoning benchmark (identical workloads, dedicated CPU core, repetitions, memory, timeouts) and additional measurements | 8.3, 9.3 |
| `exp_validity/` | Association between adherence to the rules and student success | 8.4, 9.4 |
| `exp_explain/` | Offline properties of the explanations; export of the mined rules | 8.5, 9.5 |
| `rules/` | Mined rules of the selected setting at cutoff 60 (pruned specific rules and generalized rules, 22 presentations) | 6 |
| `results/` | Large per-student result files | 9 |
| `figures/` | Graphviz sources of Figures 1 and 2, and Figure 3 | — |

Each folder has its own README with the commands, parameters, outputs and limitations.

## Where the results of the article come from
| Article | File |
|---|---|
| Table 2 (dataset statistics) | `exp_baselines/dataset_stats.csv` |
| Tables 5 and 6 (recommendation quality) | `exp_baselines/summary.csv`, `exp_semantic/summary_tuned.csv`, `exp_comparison/task1_*.csv`, `exp_comparison/task3_presentation_level_c60_k10.csv` |
| Table 7 (ablation) | `exp_comparison/task2_ablation_c60_k10.csv` |
| Table 8 (chronological evaluation) | `exp_chrono/step2_chrono_vs_within.csv`, `exp_chrono/chrono_safe_summary.csv`, `exp_robustness/chrono_table_c60.csv` |
| Table 9 (cutoff-limited training) | `exp_robustness/fallback_filter_summary.csv`, `exp_robustness/fallback_tests.csv` |
| Section 7.5 (verification of the implementations) | `exp_robustness/gen/` |
| Table 10 and Figure 3 (reasoning benchmark) | `exp_bench/bench_summary.csv`, `exp_bench/timeout_rates.csv`, `exp_bench/bench_extra.csv` |
| Section 9.4 (association with success) | `exp_validity/regression_adherence.csv`, `exp_validity/tercile_success.csv` |
| Table 11 (explanations) | `exp_explain/summary.csv` |

## Environment
Python 3.13, pandas 3.0, NumPy, SciPy 1.18, statsmodels 0.15, mlxtend 0.25, rdflib 7.6, owlready2 0.51 (with its HermiT reasoner),
pySHACL 0.40, pyoxigraph 0.5, psutil, matplotlib; Java 21 for the OWL reasoners.

Pellet: the Jena build bundled with owlready2 0.51 requires a newer Java version than 21. We therefore ran Pellet 2.3.1 with the
jar files of owlready2 0.47; copy the `pellet/` jar files of an owlready2 0.47 installation (`pip download owlready2==0.47`) into
`exp_semantic/pellet_java21/`.

All paths in the scripts are relative to the root of this repository; run the scripts from the root, after the cache
preparation scripts (`exp_baselines/prepare_cache.py`, `exp_chrono/prep.py` and `exp_bench/prepare.py`).
Common settings: seed 42, 20% test students, cutoff days 30/60/90, K = 5 and 10, minimum support 0.05, minimum confidence 0.7,
rules of two items, learning resources used by at least five students.

## License
Code: MIT (see `LICENSE`). Ontology, mined rules and result files: CC BY 4.0.

## Citation
Please cite the article and this repository (see `CITATION.cff`).
