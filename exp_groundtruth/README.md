# Robustness to the definition of the ground truth

`PYTHONHASHSEED=2 python exp_groundtruth/run_gt_variants.py 2`  (argument: number of processes)

At cutoff 60, K = 10, with complete training data and the same splits and recommendation lists as Table 1, the
recommendations of every method are evaluated against four ground truths:

- `full`: every learning resource first used after the cutoff, up to the end of the course (definition of the article);
- `window14` and `window7`: the learning resources first used in the 14 or 7 days after the cutoff;
- `nontrivial`: the full ground truth without the learning resources used by more than 80% of the successful training
  students of the presentation.

A test student whose ground truth is empty in a variant is not evaluated in that variant. The `full` variant reproduces the
values of Table 1. Outputs: `gt_variants_per_presentation.csv` (P@10, R@10, NDCG@10 and Hit@10 per presentation, method and
variant) and `novelty_per_presentation.csv` (mean share of successful training students who used the recommended
resources, share of recommended resources outside the 20% most used ones, catalog coverage). These results are summarized in
the limitations of the article (section 9).

Averaged over the 22 presentations (NDCG@10):

| Method | full | window14 | nontrivial |
|---|---|---|---|
| Our approach | 0.761 | 0.220 | 0.054 |
| Plain ARM, successful students, no lift threshold | 0.761 | 0.220 | 0.054 |
| Popularity, successful students | 0.787 | 0.220 | 0.038 |
| Knowledge graph random walk, successful students | 0.787 | 0.222 | 0.038 |
| Item-kNN, successful students | 0.784 | 0.250 | 0.048 |
| Popularity, all students | 0.657 | 0.296 | 0.041 |
| Plain ARM, all students, lift 1.2 | 0.671 | 0.314 | 0.074 |
| Item-kNN, all students | 0.722 | 0.341 | 0.056 |

Note on popularity: `rec_popularity` in `oulad_pipeline.py` orders learning resources with the same number of users in the
order of a Python set, which depends on the hash seed of the interpreter. The NDCG@10 of popularity at cutoff 60 thus varies
by at most 0.003 between runs (0.785 to 0.788 for popularity trained on successful students); `PYTHONHASHSEED=2` reproduces
the published values. No conclusion of the article depends on this order.
