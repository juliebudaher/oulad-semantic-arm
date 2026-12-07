# Temporal validity: chronological and cutoff-limited evaluations (Sections 7.2, 8.2 and S4)

Shared settings: site level, learning resources used by at least five students, K = 10, support 0.05, confidence 0.7, rules of
two items. The framework uses the selected setting (rules of successful students, no lift threshold). As a check, the "paper"
variant of `step3_prospective.py` reproduces `exp_semantic/summary_tuned.csv` exactly (cutoff 60: NDCG@10 0.7606).

## Commands (from the root of the repository)

```
python exp_chrono/prep.py               # per-presentation first-use tables and resource features
python exp_chrono/align.py              # study of simple alignment keys
python exp_chrono/align2.py             # retrospective alignment (behavioural profile) and co-usage check
python exp_chrono/step2_chrono.py       # chronological evaluation with the retrospective alignment
python exp_chrono/step2_reference.py    # matched within-presentation reference
python exp_chrono/chrono_safe.py        # cutoff-safe alignment, chronological evaluation and reference
python exp_chrono/step3_prospective.py  # cutoff-limited training within each presentation
python exp_chrono/step3_ablation.py     # ablation of the framework with cutoff-limited training
```

## Alignment of the learning resources

The identifiers of the learning resources are not shared between presentations, and the key (activity type, week_from,
week_to) is available for only 17.6% of them (`align.py`, `alignment_quality.csv`). We therefore match the learning resources
of two presentations within each activity type (Hungarian algorithm) with the cost:

    EMD of the first-use-week distributions (in weeks) + |difference of logit share of users| + 0.5 × |difference of log(1 + median clicks)|

A pair is kept only when it is a mutual nearest neighbour, passes a ratio test (best cost ≤ 0.8 × second best, on both sides)
and has a cost of at most 2.

- Retrospective alignment (`align2.py`, `alignment_map_fingerprint.csv`): profiles computed over the whole presentations.
  It covers 21% of the learning resources of the later presentation and 30% of the ground truth at cutoff 60; the co-usage
  lifts of the aligned resources are correlated between presentations (Spearman 0.89, against 0.36 for a random alignment).
  Since it uses the whole history of the later presentation, it stands for a mapping provided by the VLE or an instructor.
- Cutoff-safe alignment (`chrono_safe.py`, `chrono_safe_alignment.csv`): profiles computed with the interactions up to the
  cutoff day only, for both presentations, without the click term. It covers 14% of the learning resources and 10% of the
  ground truth at cutoff 60 (co-usage correlation 0.75, against 0.34 for a random alignment).

## Chronological evaluation

- Pairs: consecutive years of the same semester (2013B→2014B, 2013J→2014J, 9 pairs) and February→October presentations of the
  same year (2013B→2013J, 2014B→2014J, 9 pairs). 2013J→2014B is excluded, since 2013J has not ended when 2014B starts.
- Training: all students of the earlier presentation, with their complete histories mapped to the aligned resources; the
  outcome-aware variants use the final results of the earlier presentation.
- Test: the test students of the later presentation (the 20% of the article's split); input = aligned resources used up to the
  cutoff day, ground truth = aligned resources first used after it.
- Reference: the within-presentation protocol on the later presentation, with the same aligned resources and the same test
  students. Results with and without the students who had been registered in the earlier presentation are given in
  `chrono_safe_per_pair.csv`.

## Cutoff-limited training (`step3_prospective.py`)

Same split as the article for the 22 presentations at cutoffs 30, 60 and 90. Variants of the training data: `paper` (complete
histories), `trunc_all` (learning resources first used by the training students up to the cutoff day, no outcome filter), and
`trunc_succ` and `full_all` for decomposition. The test inputs and ground truths are the same in every variant. The fallback
baselines of Table 5 are in `exp_robustness/`.

## Notes

- The chronological results concern only the aligned learning resources, so their absolute values are not comparable with the
  main tables; they are compared with the matched within-presentation reference.
- Plain ARM uses `semrec.mine_pairs` (exact pair counting) followed by the ranking by confidence and then lift.
