# Knowledge graph baseline: personalized PageRank (random walk with restart)

`python exp_kg/run_ppr.py` (from the root of the repository, after `exp_chrono/prep.py`).

- Graph: training students -- learning resources they used; learning resource -- activity type; activity type -- super-class.
  The walk restarts uniformly on the learning resources used by the test student; unused catalog resources are ranked by
  their stationary probability (ties by identifier). Variant without the hierarchy nodes: `ppr_usage`.
- The restart probability (0.15, 0.3, 0.5) is selected on a validation split of the training students at cutoff 60.
- Settings: complete histories (trained on the successful students and on all students) and cutoff-limited training data.
- Outputs: `validation.csv`, `ppr_per_presentation.csv`, `ppr_per_user.csv.gz`, `ppr_summary.csv`, and `ppr_tests.csv`
  (approach vs random walk: mean difference, bootstrap 95% interval over the presentations, wins, Wilcoxon p-value before correction).
