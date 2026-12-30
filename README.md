# Compiling Mined Association Rules into Executable Semantic Knowledge for Explainable Recommendation of Learning Resources

Code, ontology, mined rules and result files of the article by Julie Bu Daher and Mahmoud Skafi
(Department of Mathematics and Computer Science, Beirut Arab University), submitted to *Knowledge-Based Systems*.
The article builds on our INFUS 2025 paper (https://doi.org/10.1007/978-3-031-98565-2_20).
Section, table and figure numbers below refer to the submitted article; "S" numbers refer to its supplementary material.

## Data
The experiments use the Open University Learning Analytics Dataset (OULAD; Kuzilek et al., *Scientific Data* 4, 170171, 2017,
https://doi.org/10.1038/sdata.2017.171), CC BY 4.0. It is not redistributed here. Download it from
https://analyse.kmi.open.ac.uk/open-dataset and place the seven CSV files in a folder `OULAD/` at the root of this repository.
The same data are also distributed by the UCI Machine Learning Repository (https://doi.org/10.24432/C5KK69); this copy marks
missing values with `?`, so run `python exp_baselines/normalize_uci.py` once before the other scripts. With this
conversion, the cache preparation reproduces `exp_chrono/resource_features.csv` exactly.

## Layout
| Folder | Content | Section of the article |
|---|---|---|
| `oulad_recsys/` | Shared pipeline: loading, time-based split, metrics, popularity, item-kNN and plain ARM | 4.1, 7.1 |
| `exp_baselines/` | Baselines on the 22 presentations, sensitivity analysis, FP-Growth equivalence check | 8.1, S1, S3 |
| `exp_semantic/` | Ontology (`ontology/oulad_edu_tbox.ttl`), knowledge graph, semantic recommender (`semrec.py`), validation of the settings, code snippets of the rules (`snippets/`) | 4.2, 4.3, 5, 6, 8.1, S2 |
| `exp_comparison/` | Plain ARM under the same conditions, ablation of the selected setting, presentation-level statistics, availability of the recommended resources | 8.1, S3 |
| `exp_kg/` | Knowledge graph baseline (personalized PageRank over the knowledge graph) | 7.1, 8.1, 8.2, S3 |
| `exp_chrono/` | Chronological and cutoff-limited evaluations, retrospective and cutoff-safe resource alignment | 7.2, 8.2, S4 |
| `exp_robustness/` | Fallback baselines, training-only resource filter, verification of all rule kinds in the four rule languages (including the batched verification), benchmark of the generalized rules, module-level statistics | 6.4, 8.1, 8.2, 8.3, S3 |
| `exp_bench/` | Controlled reasoning benchmark (identical workloads, dedicated CPU core, repetitions, memory, timeouts) and additional measurements | 7.3, 8.3 |
| `exp_validity/` | Association between adherence to the rules and student success | 7.4, 8.5, S5 |
| `exp_groundtruth/` | Robustness of the recommendation results to the definition of the ground truth (time windows, non-trivial resources, novelty) | 9 |
| `exp_explain/` | Offline properties of the explanations, justification of the recommendations with the fallbacks; export of the mined rules | 7.4, 8.4 |
| `rules/` | Mined rules of the selected setting at cutoff 60 (pruned specific rules and generalized rules, 22 presentations) | 5 |
| `results/` | Large per-student result files | 8 |
| `figures/` | Graphviz source of Figure 2, and Figure 3 | — |

Each folder has its own README with the commands, parameters, outputs and limitations. In file names and in the `method` columns of the result files, `framework` designates the approach of the article.

## Where the results of the article come from
| Article | File |
|---|---|
| Tables S1 and S2 (dataset statistics) | `exp_baselines/dataset_stats.csv` |
| Table 1 and Table S3 (recommendation quality) | `exp_baselines/summary.csv`, `exp_semantic/summary_tuned.csv`, `exp_comparison/task1_*.csv`, `exp_comparison/task3_presentation_level_c60_k10.csv`, `exp_kg/ppr_summary.csv`, `exp_kg/ppr_tests.csv` |
| Table 2 (ablation) | `exp_comparison/task2_ablation_c60_k10.csv` |
| Table 3 (cutoff-limited training) | `exp_robustness/fallback_filter_summary.csv`, `exp_robustness/fallback_tests.csv`, `exp_kg/ppr_summary.csv`, `exp_kg/ppr_tests.csv` |
| Section 6.4 (verification of the implementations) | `exp_robustness/gen/` (including `lists_oxigraph_batched.csv`) |
| Table 4 and Figure 3 (reasoning benchmark) | `exp_bench/bench_summary.csv`, `exp_bench/timeout_rates.csv`, `exp_bench/bench_extra.csv` |
| Table 5 (benchmark of the generalized rules) | `exp_robustness/gen/bench_generalized_median.csv`, `exp_robustness/gen/bench_generalized_reps.csv` |
| Table 6 (explanations) | `exp_explain/summary.csv` |
| Table 7 (justification with the fallbacks) | `exp_explain/expl_compare_summary.csv` |
| Section 8.5 and S5 (association with success) | `exp_validity/regression_adherence.csv`, `exp_validity/tercile_success.csv` |
| Table S4 (chronological evaluation) | `exp_chrono/step2_chrono_vs_within.csv`, `exp_chrono/chrono_safe_summary.csv`, `exp_robustness/chrono_table_c60.csv` |
| Limitations, section 9 (ground-truth variants) | `exp_groundtruth/gt_variants_per_presentation.csv`, `exp_groundtruth/novelty_per_presentation.csv` |

## Environment
Python 3.13, pandas 3.0, NumPy, SciPy 1.18, statsmodels 0.15, mlxtend 0.25, rdflib 7.6, owlready2 0.51 (with its HermiT reasoner),
pySHACL 0.40, pyoxigraph 0.5, pyarrow, psutil, matplotlib; Java 21 for the OWL reasoners.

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
