"""
Data pipeline, baselines and evaluation for the extended paper
"Ontology-Enhanced Association Rule Mining for Explainable and
Outcome-Aware Learning Recommendations" (journal version of the INFUS 2025 paper).

What it does
------------
1. Loads OULAD (studentInfo.csv, studentVle.csv, vle.csv) for one or more
   module-presentations.
2. Builds per-student transactions at resource level (id_site) or at
   activity-type level (to reproduce the conference setting).
3. Time-based protocol: for each test student, resources used up to day
   `cutoff_day` are the input; resources used for the first time after the
   cutoff are the ground truth.
4. Baselines: popularity, plain ARM (FP-Growth, ranked by confidence),
   item-kNN collaborative filtering.
5. Metrics: Precision@K, Recall@K, NDCG@K, HitRate@K, catalog coverage,
   user coverage; paired Wilcoxon tests between methods.

The semantic (ontology) recommender plugs in later as another function
with the same signature as the baselines: (train, test_inputs, k) -> dict.

Usage
-----
    python oulad_pipeline.py --data_dir path/to/OULAD --modules AAA_2013J \
        --cutoff_day 60 --level site --outcome_filter success

Dataset: Kuzilek, Hlosta, Zdrahal (2017), Sci. Data 4:170171,
https://analyse.kmi.open.ac.uk/open_dataset (CC-BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SUCCESS = {"Pass", "Distinction"}
# mlxtend computes extra metrics (certainty) that divide by zero on some rules.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="mlxtend")


# --------------------------------------------------------------------------
# 1. Loading and transactions
# --------------------------------------------------------------------------

def load_oulad(data_dir: str, modules: list[str]) -> pd.DataFrame:
    """Return one row per (student, module, presentation, site, first day used),
    with activity type and final result attached.

    `modules` entries look like "AAA_2013J" (code_module_code_presentation).
    """
    info = pd.read_csv(f"{data_dir}/studentInfo.csv")
    vle = pd.read_csv(f"{data_dir}/vle.csv")
    svle = pd.read_csv(f"{data_dir}/studentVle.csv")

    keep = {tuple(m.split("_")) for m in modules}
    mask = [(a, b) in keep for a, b in zip(svle.code_module, svle.code_presentation)]
    svle = svle[mask]

    # Daily click summaries -> first day each student used each resource.
    first = (svle.groupby(["id_student", "code_module", "code_presentation", "id_site"])
                 .agg(first_day=("date", "min"), clicks=("sum_click", "sum"))
                 .reset_index())
    first = first.merge(vle[["id_site", "code_module", "code_presentation", "activity_type"]],
                        on=["id_site", "code_module", "code_presentation"], how="left")
    first = first.merge(info[["id_student", "code_module", "code_presentation", "final_result"]],
                        on=["id_student", "code_module", "code_presentation"], how="left")
    first["activity_type"] = first["activity_type"].fillna("unknown").str.strip().str.lower()
    # Student key unique per module-presentation.
    first["sid"] = (first.id_student.astype(str) + "_" + first.code_module + "_"
                    + first.code_presentation)
    first["site"] = "site_" + first.id_site.astype(str)
    return first


def item_column(level: str) -> str:
    if level == "site":
        return "site"
    if level == "activity_type":
        return "activity_type"
    raise ValueError("level must be 'site' or 'activity_type'")


@dataclass
class Split:
    train: dict[str, set]                 # student -> full set of items (for mining)
    test_input: dict[str, set]            # student -> items used up to cutoff
    test_truth: dict[str, set]            # student -> new items used after cutoff
    item_universe: set = field(default_factory=set)
    train_outcomes: dict[str, str] = field(default_factory=dict)


def build_split(df: pd.DataFrame, level: str, cutoff_day: int, test_frac: float = 0.2,
                outcome_filter: str = "all", min_item_students: int = 5,
                seed: int = 42) -> Split:
    """Split students into train/test.

    Train students contribute their full histories for mining. Test students
    contribute input (<= cutoff_day) and ground truth (first used > cutoff_day,
    not already in the input). `outcome_filter='success'` keeps only Pass and
    Distinction students for mining (outcome-aware rules).
    """
    col = item_column(level)
    # Drop very rare items: they cannot form frequent patterns anyway.
    counts = df.groupby(col).sid.nunique()
    df = df[df[col].isin(counts[counts >= min_item_students].index)]

    rng = np.random.default_rng(seed)
    students = np.array(sorted(df.sid.unique()))
    rng.shuffle(students)
    n_test = int(len(students) * test_frac)
    test_ids, train_ids = set(students[:n_test]), set(students[n_test:])

    outcomes = df.drop_duplicates("sid").set_index("sid").final_result.to_dict()

    train = {}
    for sid, g in df[df.sid.isin(train_ids)].groupby("sid"):
        if outcome_filter == "success" and outcomes.get(sid) not in SUCCESS:
            continue
        train[sid] = set(g[col])

    test_input, test_truth = {}, {}
    for sid, g in df[df.sid.isin(test_ids)].groupby("sid"):
        # At activity-type level, an item's first day = earliest of its sites.
        firsts = g.groupby(col).first_day.min()
        before = set(firsts[firsts <= cutoff_day].index)
        after = set(firsts[firsts > cutoff_day].index) - before
        if before and after:          # need something to match and something to predict
            test_input[sid], test_truth[sid] = before, after

    return Split(train, test_input, test_truth, set(df[col].unique()),
                 {s: outcomes.get(s) for s in train})


# --------------------------------------------------------------------------
# 2. Baselines. Each returns {student: ranked list of recommended items}.
# --------------------------------------------------------------------------

def rec_popularity(split: Split, k: int) -> dict[str, list]:
    pop = defaultdict(int)
    for items in split.train.values():
        for i in items:
            pop[i] += 1
    ranked = sorted(pop, key=pop.get, reverse=True)
    return {s: [i for i in ranked if i not in inp][:k] for s, inp in split.test_input.items()}


def mine_rules(split: Split, min_support: float, min_confidence: float,
               min_lift: float, max_len: int = 3) -> pd.DataFrame:
    """FP-Growth + single-consequent rules (as in the conference paper)."""
    from mlxtend.frequent_patterns import association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder

    te = TransactionEncoder()
    onehot = te.fit(list(split.train.values())).transform(list(split.train.values()))
    X = pd.DataFrame(onehot, columns=te.columns_)
    freq = fpgrowth(X, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence,
                              num_itemsets=len(X))
    rules = rules[(rules.lift >= min_lift) & (rules.consequents.apply(len) == 1)]
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]].reset_index(drop=True)


def rec_arm(split: Split, k: int, rules: pd.DataFrame) -> dict[str, list]:
    """Plain ARM: a rule fires if its antecedent is in the student's input;
    each candidate item is scored by the best confidence among firing rules
    (ties broken by lift)."""
    ante = [frozenset(a) for a in rules.antecedents]
    cons = [next(iter(c)) for c in rules.consequents]
    conf, lift = rules.confidence.to_numpy(), rules.lift.to_numpy()
    out = {}
    for s, inp in split.test_input.items():
        score = {}
        for a, c, cf, lf in zip(ante, cons, conf, lift):
            if c not in inp and a <= inp:
                if (cf, lf) > score.get(c, (-1, -1)):
                    score[c] = (cf, lf)
        out[s] = sorted(score, key=score.get, reverse=True)[:k]
    return out


def rec_itemknn(split: Split, k: int, neighbors: int = 50) -> dict[str, list]:
    """Item-based CF with cosine similarity on the binary student x item matrix."""
    items = sorted(split.item_universe)
    idx = {i: j for j, i in enumerate(items)}
    M = np.zeros((len(split.train), len(items)), dtype=np.float32)
    for r, its in enumerate(split.train.values()):
        for i in its:
            M[r, idx[i]] = 1.0
    norms = np.linalg.norm(M, axis=0)
    norms[norms == 0] = 1.0
    S = (M.T @ M) / np.outer(norms, norms)
    np.fill_diagonal(S, 0.0)
    if neighbors < len(items):                      # keep top-n neighbours per item
        thr = -np.sort(-S, axis=1)[:, neighbors - 1:neighbors]
        S = np.where(S >= thr, S, 0.0)
    out = {}
    for s, inp in split.test_input.items():
        cols = [idx[i] for i in inp if i in idx]
        scores = S[cols].sum(axis=0) if cols else np.zeros(len(items))
        scores[cols] = -np.inf
        top = np.argsort(-scores)[:k]
        out[s] = [items[j] for j in top if scores[j] > 0]
    return out


# --------------------------------------------------------------------------
# 3. Metrics
# --------------------------------------------------------------------------

def per_user_metrics(recs: dict[str, list], truth: dict[str, set], k: int) -> pd.DataFrame:
    rows = []
    for s, rel in truth.items():
        r = recs.get(s, [])[:k]
        hits = [1 if i in rel else 0 for i in r]
        dcg = sum(h / math.log2(p + 2) for p, h in enumerate(hits))
        idcg = sum(1 / math.log2(p + 2) for p in range(min(len(rel), k)))
        rows.append({"sid": s,
                     f"P@{k}": sum(hits) / k,
                     f"R@{k}": sum(hits) / len(rel),
                     f"NDCG@{k}": dcg / idcg if idcg else 0.0,
                     f"Hit@{k}": 1.0 if any(hits) else 0.0,
                     "has_rec": 1.0 if r else 0.0})
    return pd.DataFrame(rows).set_index("sid")


def evaluate(methods: dict[str, dict[str, list]], split: Split, k: int):
    per_user = {m: per_user_metrics(r, split.test_truth, k) for m, r in methods.items()}
    summary = []
    for m, df in per_user.items():
        recommended = {i for lst in methods[m].values() for i in lst[:k]}
        summary.append({"method": m,
                        **df.drop(columns="has_rec").mean().round(4).to_dict(),
                        "user_coverage": round(df.has_rec.mean(), 4),
                        "catalog_coverage": round(len(recommended) / len(split.item_universe), 4)})
    return pd.DataFrame(summary).set_index("method"), per_user


def significance(per_user: dict[str, pd.DataFrame], reference: str, metric: str) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test of every method against `reference`."""
    rows = []
    base = per_user[reference][metric]
    for m, df in per_user.items():
        if m == reference:
            continue
        diff = df[metric] - base
        p = wilcoxon(df[metric], base).pvalue if (diff != 0).any() else 1.0
        rows.append({"method": m, "vs": reference, "metric": metric,
                     "mean_diff": round(diff.mean(), 4), "p_value": p})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Command line
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--modules", nargs="+", required=True, help="e.g. AAA_2013J BBB_2014B")
    ap.add_argument("--level", default="site", choices=["site", "activity_type"])
    ap.add_argument("--cutoff_day", type=int, default=60)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--outcome_filter", default="success", choices=["all", "success"])
    ap.add_argument("--min_support", type=float, default=0.05)
    ap.add_argument("--min_confidence", type=float, default=0.7)
    ap.add_argument("--min_lift", type=float, default=1.2)
    ap.add_argument("--max_len", type=int, default=3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    df = load_oulad(args.data_dir, args.modules)
    split = build_split(df, args.level, args.cutoff_day, outcome_filter=args.outcome_filter)
    print(f"train students={len(split.train)}  test students={len(split.test_input)}  "
          f"items={len(split.item_universe)}")

    rules = mine_rules(split, args.min_support, args.min_confidence, args.min_lift, args.max_len)
    print(f"rules={len(rules)}")

    methods = {"popularity": rec_popularity(split, args.k),
               "plain_arm": rec_arm(split, args.k, rules),
               "item_knn": rec_itemknn(split, args.k)}
    summary, per_user = evaluate(methods, split, args.k)
    sig = significance(per_user, "plain_arm", f"NDCG@{args.k}")

    print(summary.to_string())
    print(sig.to_string(index=False))
    summary.to_csv(f"{args.out}_summary.csv")
    sig.to_csv(f"{args.out}_significance.csv", index=False)
    rules.assign(antecedents=rules.antecedents.apply(sorted),
                 consequents=rules.consequents.apply(sorted)).to_csv(f"{args.out}_rules.csv", index=False)
    with open(f"{args.out}_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
