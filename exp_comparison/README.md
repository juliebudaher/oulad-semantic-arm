# Approach vs plain ARM under the same conditions, ablation and statistics (Sections 8.1 and S3)

## Commands (from the root of the repository)

```
taskset -c 0 python exp_comparison/run_comparison.py     # all 22 presentations (about 6 min)
taskset -c 0 python exp_comparison/check_equivalence.py  # consistency checks -> checks.txt
taskset -c 0 python exp_comparison/analyze.py            # summary tables (task*.csv)
```

The large per-student output `per_user_comparison.csv.gz` is stored in `results/`.

## Setup

- Split: `build_split(level='site', cutoff, test_frac=0.2, outcome_filter, min_item_students=5, seed=42)`, cutoffs 30/60/90,
  K 5/10. The test students and ground truths are identical for every training population.
- Framework (selected setting): `semrec.SemanticModel` trained on the successful students with support 0.05, confidence 0.7
  and no lift threshold. Its per-student results are identical to `exp_semantic/summary_tuned.csv` (`checks.txt`).
- Plain ARM under the same conditions: the same rules without the semantic layer (no generalized rules, no pruning, no tiers),
  ranked by confidence and then lift, with the learning resources already used excluded. The rules are identical to those of
  mlxtend apriori and association rules on AAA_2013J, DDD_2013J and GGG_2014J (`checks.txt`).
- Ablations (cutoff 60, K 10): without hierarchy, without pruning, without ranking (random order with seed 42) and without
  closed-world handling.

## Outputs

| File | Content |
|---|---|
| `task1_framework_vs_fair_arm.csv`, `task1_per_presentation_c60_k10.csv` | Framework vs plain ARM under the same conditions, all cutoffs and K |
| `task2_ablation_c60_k10.csv`, `task2_generalised_share_c60.csv`, `task2_subgroups_c60_k10.csv`, `task2_catalog_diversity_c60_k10.csv`, `rule_counts.csv`, `task2_rule_counts_summary.csv` | Ablation, share of the generalized rules, cold-start students, catalog coverage and diversity, rule counts |
| `task3_presentation_level_c60_k10.csv`, `task3_mixedlm_c60_k10.csv` | Bootstrap confidence intervals over the presentations (10,000 resamples, seed 42), Wilcoxon tests over the 22 presentation means with the Holm correction, mixed model |
| `task4_availability_c60_k10.csv`, `availability_per_presentation.csv` | Share of the recommended resources used by a training student before the cutoff, and planned after the cutoff week |
| `catalog_coverage_all.csv`, `catalog_diversity_per_presentation.csv` | Coverage and diversity per presentation |
| `results/pairs_framework_vs_fair.csv.gz` | Per student: identical lists, overlap and origin of each recommendation |

Definitions: cold-start students have at most five learning resources before the cutoff; diversity is the number of distinct
activity types and super-classes in a list of ten recommendations; a resource is considered available when a training student
used it before the cutoff day.

## Notes

- Popularity, item-kNN and plain ARM with all students were recomputed in the same run to obtain their lists; they differ from
  the values of `exp_baselines` only through the order of ties (at most 0.0004 in overall NDCG).
- Without a lift threshold, the pruning removes the specific rules whose lift is at most 1 (1,916 of the 2,180 removed rules
  per presentation on average), since the rule with an empty antecedent has a higher confidence.
- The test students are used only for evaluation; no parameter was tuned on them.
