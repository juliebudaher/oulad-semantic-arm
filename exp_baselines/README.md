# Baselines (Sections 8.1 and S3)

Popularity, item-kNN and plain ARM on the 22 module-presentations of OULAD, sensitivity analysis of plain ARM and the check
that the exact pair counting gives the same rules as FP-Growth. `oulad_pipeline.py` is a copy of `oulad_recsys/oulad_pipeline.py`.

## Commands (from the root of the repository)

```
python exp_baselines/prepare_cache.py               # split studentVle.csv per presentation into exp_baselines/cache/ (about 20 s)
python exp_baselines/run_baselines.py --workers 2   # main grid, rules of three items, activity types, sensitivity (about 7 min, 2 CPUs)
python exp_baselines/run_itemknn_success.py         # popularity and item-kNN trained on successful students
python exp_baselines/significance.py                # significance.csv
python exp_baselines/check_miner_equivalence.py     # optional: apriori and FP-Growth give identical rules -> miner_equivalence.txt
```

## Protocol

- The 22 module-presentations are analysed separately (B and J presentations are never merged).
- `build_split(level, cutoff, test_frac=0.2, outcome_filter, min_item_students=5, seed=42)`. The test students and their
  ground truth do not depend on `outcome_filter`; the script checks this for every presentation and cutoff.
- The rules are mined from the complete histories of the training students; they are mined once per presentation and
  training population and applied to the inputs at cutoffs 30, 60 and 90.

## Runs

| Block | Level | Cutoffs | K | Methods |
| --- | --- | --- | --- | --- |
| Main grid, 22 presentations | site | 30, 60, 90 | 5, 10 | popularity, item-kNN (50 neighbours), plain ARM (all students), plain ARM (successful students) |
| Rules of three items, 5 presentations (AAA_2013J, AAA_2014J, GGG_2013J, GGG_2014B, GGG_2014J) | site | 60 | 5, 10 | plain ARM (all, successful) |
| Conference setting, 22 presentations | activity_type | 60 | 5, 10 | plain ARM (all) and popularity |
| Sensitivity: AAA_2013J, BBB_2014J, DDD_2013J, FFF_2014J | site | 60 | 10 | plain ARM, support {0.02, 0.05, 0.1, 0.2} × confidence {0.5, 0.7, 0.9}, lift 1.2 |

ARM thresholds of the main grid: support 0.05, confidence 0.7, lift 1.2, rules of two items. "Successful" means students
whose final result is Pass or Distinction.

## Notes

- The frequent itemsets are computed with mlxtend `apriori` instead of `fpgrowth`, which is 30 to 100 times slower on
  these data; both return exactly the same rules, supports, confidences and lifts (`miner_equivalence.txt`).
- With three items, the number of rules reaches several hundred thousand per presentation; this setting was therefore only
  run on the five smaller presentations listed above.

## Outputs

- `summary.csv`: one row per presentation × level × cutoff × K × method, with mean P, R, NDCG and Hit, user coverage,
  catalog coverage, number of rules and itemsets, mining time and the numbers of training and test students and items.
- `dataset_stats.csv`: statistics of Tables S1 and S2 (students, learning resources, interactions, final results, test students and
  sizes of the inputs and ground truths per cutoff).
- `sensitivity.csv`: number of itemsets and rules, mining time and metrics for each threshold combination.
- `significance.csv`: Wilcoxon tests per presentation (NDCG@10 per student, cutoff 60) with the Holm correction, and
  Friedman and Wilcoxon tests over the 22 presentation means.
- `run_log.txt`: rule counts and timings.
