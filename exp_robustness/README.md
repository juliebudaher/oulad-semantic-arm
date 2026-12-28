# Robustness checks and verification of the implementations (Sections 6.4, 8.1, 8.2, 8.3 and S3)

All scripts are run from the root of the repository, after `exp_chrono/prep.py`.

## Fallback baselines and training-only resource filter

`python exp_robustness/run_fallback_filter.py`

- Cutoff-limited setting (`A_cutoff_limited`): training data = learning resources first used by the training students up to
  the cutoff day, without outcome filter. Methods: plain ARM (support 0.05, confidence 0.7, no lift threshold), plain ARM
  completed with the most popular unused resources (popularity fallback), plain ARM completed first with the popular unused
  resources of the activity types used by the student and then with popular ones (type fallback), the approach, the
  approach without hierarchy, popularity and item-kNN.
- Training-only filter (`B_trainfilter_full`, `B_trainfilter_cutoff_limited`): the filter of rare learning resources (fewer
  than five students) is fitted on the training students only and restricts only the candidates; the inputs and ground truths
  of the test students are not filtered. Same test students as in the article.
- Outputs: `fallback_filter_summary.csv` (means over the 22 presentations) and `fallback_filter_per_presentation.csv`;
  `make_tables.py` (below) derives `fallback_tests.csv` (approach vs each method in the cutoff-limited setting: mean difference, bootstrap 95% confidence
  interval over the presentations, wins, Wilcoxon p-value and Holm correction over the five comparisons of each cutoff).
- The popularity baseline of this script breaks ties by resource identifier; the popularity values of the article come from
  `oulad_recsys` (identical means at three decimals).

## Execution of all rule kinds in the four rule languages

`python exp_robustness/gen_reasoning.py suite | real AAA_2013J 30 | lists | lists_part2`

- Rule kinds: resource → resource, class → resource, resource → class and class → class. A rule applies when the student used
  the antecedent resource or a learning resource of the antecedent class; it recommends the consequent resource if it is
  unused, or every unused learning resource of the catalog that belongs to the consequent class.
- `suite`: four rules (one of each kind) and five students (no URL used, some URLs used, all URLs used, no antecedent, all
  consequents used), with 11 expected triples (student, rule, resource); it also runs the encoding
  `not (usedResource some C)` for comparison. Output `gen/suite.csv`.
- `real`: 65 rules of AAA_2013J (30, 20, 10 and 5 of the four kinds; class consequents with at most 20 members) and 30 test
  students, with the six configurations. Output `gen/real_AAA_2013J.csv`.
- `lists`, `lists_part2`: all the rules of each presentation executed with SPARQL in Oxigraph in two stages (rules with a class
  consequent only for the students with fewer than ten first-tier candidates); the lists of ten recommendations rebuilt from
  the triples are compared with those of the approach. Outputs `gen/lists_oxigraph.csv` and `gen/lists_oxigraph_part2.csv`, combined in `gen/lists_oxigraph_all.csv`. In the cutoff-limited setting,
  seven presentations of modules DDD and FFF exceeded the memory of the machine (8 GB) when all the students were processed
  together; they are verified in batches of ten students by `gen_batched.py verify` (below).

## Batched verification and benchmark of the generalized rules

`python exp_robustness/gen_batched.py verify 10 | bench | repeat`

- `verify`: the seven presentations DDD_2013J, DDD_2014B, DDD_2014J, FFF_2013B, FFF_2013J, FFF_2014B and FFF_2014J in the
  cutoff-limited setting, executed in two stages with SPARQL in Oxigraph by batches of ten test students and compared with the
  Python reference (triples) and with the lists of the approach. Output `gen/lists_oxigraph_batched.csv` (Section 8.3).
- `bench`: AAA_2013J with complete training data, first 50 test students, for each rule kind the 10 and 50 rules with the
  highest confidence, six configurations and the Python reference. Each configuration runs once in a new process with a
  time limit of 300 seconds, and its peak memory (including the Java reasoners) is sampled; an OWL configuration that
  exceeded the limit with 10 rules of a kind is not executed with 50 rules. Output `gen/bench_generalized.csv` (first execution).
- `repeat`: executes twice more every configuration of `bench` that finished within the time limit (the configurations that
  exceeded it are executed once) and reports the median of the three executions. Outputs `gen/bench_generalized_reps.csv`
  (all executions) and `gen/bench_generalized_median.csv` (Table 6).

## Summary tables

`python exp_robustness/make_tables.py` (after the scripts above, `exp_chrono/` and `exp_comparison/`) writes:

- `fallback_tests.csv`: tests of Table 4 (see above).
- `chrono_table_c60.csv`: Table S4 (chronological and within-presentation NDCG@10 for both alignments, pooled over 18 pairs),
  computed from the outputs of `exp_chrono/`.
- `module_level_c60_k10.csv`: approach vs each method at cutoff 60, K = 10, over the means of the 7 modules (Wilcoxon test;
  the smallest attainable p-value is 0.016).
