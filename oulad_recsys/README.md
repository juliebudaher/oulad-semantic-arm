# OULAD recommendation pipeline and baselines

Shared pipeline used by all the experiments: loading of OULAD, time-based split, evaluation metrics, and the popularity,
item-kNN and plain association rule mining (ARM) baselines. Copies of `oulad_pipeline.py` are included in the experiment
folders that import it; they are identical to this one.

## Setup

```
pip install pandas numpy scipy mlxtend
```

Download OULAD from https://analyse.kmi.open.ac.uk/open-dataset (CC BY 4.0) and unzip it into `OULAD/` at the root of the
repository. The pipeline reads `studentInfo.csv`, `studentVle.csv` and `vle.csv`.

## Run

```
python oulad_recsys/oulad_pipeline.py --data_dir OULAD --modules AAA_2013J \
    --level site --cutoff_day 60 --k 10 --outcome_filter success \
    --min_support 0.05 --min_confidence 0.7 --min_lift 1.2 --out results/AAA_2013J
```

| Option | Meaning |
| --- | --- |
| `--level site` / `activity_type` | Items are individual learning resources, or activity types (setting of the conference paper) |
| `--cutoff_day` | Learning resources used up to the cutoff day are the input; those first used after it are the ground truth |
| `--outcome_filter success` | Mine the rules only from Pass/Distinction students; `all` uses every training student |
| `--max_len` | Maximum itemset length (the article uses 2) |

Outputs: `*_summary.csv` (metrics per method), `*_significance.csv` (Wilcoxon tests against plain ARM),
`*_rules.csv` (mined rules), `*_config.json`.

The B (February) and J (October) presentations are analysed separately, as recommended by the authors of the dataset.

## Methods

- `popularity`: the most used learning resources that the student has not used yet
- `plain_arm`: association rules with a single consequent, ranked by confidence and then lift
- `item_knn`: item-based collaborative filtering, cosine similarity, 50 neighbours

## Testing without the real data

```
python oulad_recsys/make_synthetic_oulad.py synthetic_oulad
python oulad_recsys/oulad_pipeline.py --data_dir synthetic_oulad --modules AAA_2013J --min_support 0.1 --min_confidence 0.5 --min_lift 1.1
```

The synthetic data only check that the code runs; their results have no meaning.
