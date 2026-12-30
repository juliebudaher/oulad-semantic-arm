# Properties of the explanations (Sections 7.4 and 8.4)

Offline analysis, without users, of the explanations of the approach and of plain ARM under the same conditions at cutoff 60
with K = 10, with the complete training data (selected setting) and with the cutoff-limited training data.

## Commands (from the root of the repository)

```
python exp_explain/explain_metrics.py   # exp_explain/summary.csv, exp_explain/per_presentation.csv, results/explanations_all.csv.gz
python exp_explain/export_rules.py      # rules/mined_rules_selected_setting_cutoff60.csv.gz
python exp_explain/expl_compare.py      # justification of the recommendations with the fallbacks (Table 7)
```

## Measures

- Fidelity: share of the explanations whose rule fires for the student and produces the recommended learning resource (or a
  class containing it) under the closed-world condition.
- Share of the test students who receive ten explained recommendations (among those with at least one recommendation).
- Share of the explanations that contain an ontology path or rely on a generalized rule.
- Confidence and lift of the cited rules (median, share with a lift of at least 1.1).

## Outputs

`summary.csv` (Table 6), `per_presentation.csv`, and the explanations of every recommendation in
`results/explanations_all.csv.gz`.

## Justification of the recommendations with the fallbacks

`expl_compare.py` records, for every recommendation slot of the approach, of plain ARM and of plain ARM completed with a
popularity or a type fallback (cutoff 60, K = 10), whether it is justified by a rule that fires for the student (with a
resource or a class consequent), only by popularity, or by type and popularity, whether it has an ontology path, and the lift
of the cited rule. Outputs `expl_compare_summary.csv` (Table 7), `expl_compare_per_presentation.csv` and
`results/expl_compare_all.csv.gz`.
