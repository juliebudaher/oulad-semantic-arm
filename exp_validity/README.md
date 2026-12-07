# Association between the recommended patterns and student success (Sections 7.4, 8.5 and S5)

Observational analysis: the students did not receive the recommendations, and all the results are associations, not causal
effects.

## Commands (from the root of the repository)

```
python exp_validity/run_validity.py   # about 26 min on 2 CPUs
python exp_validity/analyse.py        # tables
```

## Method

- For each of the 22 presentations: `build_split(level='site', cutoff_day=60, test_frac=0.2, min_item_students=5, seed=42)`
  and rules mined from the training students (support 0.05, confidence 0.7, lift 1.2, rules of two items), from the successful students
  and from all students.
- All the test students of the split are kept, including those who use nothing new after day 60.
- A rule is applicable to a student if the student used its antecedent up to day 60 and not its consequent; it is followed if
  the consequent is used for the first time after day 60. Adherence = followed rules / applicable rules, for the students with
  at least one applicable rule.
- Covariates: clicks and number of learning resources up to day 60, presentation, demographic attributes (education,
  deprivation band, age band, previous attempts, studied credits), and the share of all unused learning resources opened after
  day 60 (general activity after the cutoff).

## Samples and models

- Main sample: test students with at least one applicable rule, still registered at day 60; outcome = Pass or Distinction
  against Fail or Withdrawn. Sensitivity sample: the same without the withdrawn students.
- Logistic regressions pooled over the presentations with robust (HC1) standard errors: unadjusted, adjusted for engagement
  before day 60, presentation and demographics, and additionally adjusted for the general activity after the cutoff.
- Comparison of the rules of successful and of all students: adherence standardized within each source, stacked model with
  standard errors clustered by student.
- Terciles of adherence within each presentation.

## Outputs

`regression_adherence.csv`, `compare_rule_sources.csv`, `tercile_success.csv`, `per_presentation_summary.csv`,
`rules_per_presentation.csv`.
