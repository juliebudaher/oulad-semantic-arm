"""RQ3 educational validity: is adherence to rule-based recommendations
associated with student success?  Observational analysis on OULAD.

Run:  python run_validity.py   (outputs written next to this script)
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oulad_pipeline as op  # unmodified copy of ./oulad_recsys/oulad_pipeline.py

DATA = "./OULAD"
CUTOFF = 60
MINING = dict(min_support=0.05, min_confidence=0.7, min_lift=1.2, max_len=2)
SPLIT = dict(level="site", test_frac=0.2, min_item_students=5, seed=42)
SOURCES = ["success", "all"]


def test_ids_like_build_split(df: pd.DataFrame) -> set:
    """Reproduce exactly the test-student draw of op.build_split (same filtering,
    same RNG, same shuffle) so that we can keep ALL test students, including
    those who used nothing new after the cutoff (build_split drops them from
    test_input, which would remove precisely the non-followers)."""
    counts = df.groupby("site").sid.nunique()
    df = df[df["site"].isin(counts[counts >= SPLIT["min_item_students"]].index)]
    rng = np.random.default_rng(SPLIT["seed"])
    students = np.array(sorted(df.sid.unique()))
    rng.shuffle(students)
    n_test = int(len(students) * SPLIT["test_frac"])
    return set(students[:n_test]), df


def analyse_presentation(args):
    pres, df = args
    t0 = time.time()
    cache = f"{HERE}/parts/{pres}.pkl"
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    test_ids, dff = test_ids_like_build_split(df)
    first = dff[dff.sid.isin(test_ids)].groupby(["sid", "site"]).first_day.min()
    # n_items_pre counts only items in the filtered universe (>=5 students), as in build_split
    rows, rule_rows = [], []
    for src in SOURCES:
        split = op.build_split(df, SPLIT["level"], CUTOFF, test_frac=SPLIT["test_frac"],
                               outcome_filter=src, min_item_students=SPLIT["min_item_students"],
                               seed=SPLIT["seed"])
        assert set(split.test_input) <= test_ids
        rules = op.mine_rules(split, **MINING)
        rule_rows.append({"presentation": pres, "rule_source": src,
                          "n_train_students": len(split.train), "n_rules": len(rules)})
        if len(rules) == 0:
            continue
        # Binary student x item matrices (items = filtered universe of build_split)
        items = sorted(split.item_universe)
        idx = {it: j for j, it in enumerate(items)}
        ff = first.reset_index()
        ff = ff[ff.site.isin(idx)]
        sids = sorted(ff.sid.unique())
        sidx = {s: i for i, s in enumerate(sids)}
        P = np.zeros((len(sids), len(items)), dtype=np.float32)   # used <= cutoff
        Q = np.zeros_like(P)                                       # first used > cutoff
        r_i = ff.sid.map(sidx).to_numpy(); c_i = ff.site.map(idx).to_numpy()
        pre_m = (ff.first_day <= CUTOFF).to_numpy()
        P[r_i[pre_m], c_i[pre_m]] = 1
        Q[r_i[~pre_m], c_i[~pre_m]] = 1
        A = np.zeros((len(rules), len(items)), dtype=np.float32)
        for k, a in enumerate(rules.antecedents):
            for it in a:
                A[k, idx[it]] = 1
        cons = np.array([idx[next(iter(c))] for c in rules.consequents])
        # applicable: antecedent fully used pre-cutoff AND consequent not used pre-cutoff
        APP = ((P @ A.T) >= A.sum(1)[None, :]) & (P[:, cons] == 0)
        FOL = APP & (Q[:, cons] == 1)          # consequent first used after cutoff
        n_app, n_fol = APP.sum(1), FOL.sum(1)
        # item-level variant: distinct recommended consequents
        C = np.zeros((len(rules), len(items)), dtype=bool); C[np.arange(len(rules)), cons] = True
        cons_app = (APP.astype(np.float32) @ C.astype(np.float32)) > 0
        n_cons = cons_app.sum(1); n_cons_fol = (cons_app & (Q == 1)).sum(1)
        not_pre = len(items) - P.sum(1)
        for i, s in enumerate(sids):
            if n_app[i] == 0:
                continue
            rows.append({"presentation": pres, "sid": s, "rule_source": src,
                         "n_applicable": int(n_app[i]), "n_followed": int(n_fol[i]),
                         "adherence": n_fol[i] / n_app[i], "n_items_pre": int(P[i].sum()),
                         "n_distinct_consequents": int(n_cons[i]),
                         "item_adherence": n_cons_fol[i] / n_cons[i],
                         # general uptake: share of items not used pre-cutoff that were
                         # used after it (non-specific post-cutoff engagement)
                         "general_uptake": Q[i].sum() / not_pre[i] if not_pre[i] else np.nan})
    print(f"{pres}: {time.time()-t0:.0f}s", flush=True)
    os.makedirs(f"{HERE}/parts", exist_ok=True)
    pd.to_pickle((rows, rule_rows), cache)
    return rows, rule_rows


def main():
    t0 = time.time()
    courses = pd.read_csv(f"{DATA}/courses.csv")
    pres_list = [f"{m}_{p}" for m, p in zip(courses.code_module, courses.code_presentation)]

    # Clicks before cutoff (all VLE clicks, days <= CUTOFF, incl. pre-start days)
    svle = pd.read_csv(f"{DATA}/studentVle.csv")
    pre = svle[svle.date <= CUTOFF]
    clicks = (pre.groupby(["id_student", "code_module", "code_presentation"]).sum_click.sum()
                 .rename("clicks_pre").reset_index())
    clicks["sid"] = clicks.id_student.astype(str) + "_" + clicks.code_module + "_" + clicks.code_presentation
    del svle, pre

    df = op.load_oulad(DATA, pres_list)
    df["presentation"] = df.code_module + "_" + df.code_presentation
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)
    jobs = [(p, g.drop(columns="presentation")) for p, g in df.groupby("presentation")]
    del df

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(analyse_presentation, jobs))
    stud = pd.DataFrame([r for rows, _ in res for r in rows])
    rules = pd.DataFrame([r for _, rr in res for r in rr])

    # Attach outcomes, registration, demographics, assessment score
    info = pd.read_csv(f"{DATA}/studentInfo.csv")
    reg = pd.read_csv(f"{DATA}/studentRegistration.csv")
    info = info.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
    info["sid"] = info.id_student.astype(str) + "_" + info.code_module + "_" + info.code_presentation

    # Mean score on assessments whose deadline is after the cutoff (exam included
    # where available); outcome unaffected by pre-cutoff assessments.
    a = pd.read_csv(f"{DATA}/assessments.csv")
    sa = pd.read_csv(f"{DATA}/studentAssessment.csv").merge(a, on="id_assessment")
    sa = sa[(sa.date > CUTOFF) | sa.date.isna() & (sa.assessment_type == "Exam")]
    sa["sid"] = sa.id_student.astype(str) + "_" + sa.code_module + "_" + sa.code_presentation
    score = sa.groupby("sid").score.mean().rename("mean_score_post")

    stud = (stud.merge(info[["sid", "final_result", "date_unregistration", "highest_education",
                              "imd_band", "age_band", "num_of_prev_attempts", "studied_credits",
                              "gender", "disability"]], on="sid", how="left")
                .merge(clicks[["sid", "clicks_pre"]], on="sid", how="left")
                .merge(score, on="sid", how="left"))
    stud["clicks_pre"] = stud.clicks_pre.fillna(0)
    stud["success"] = stud.final_result.isin(op.SUCCESS).astype(int)
    stud["withdrew"] = (stud.final_result == "Withdrawn").astype(int)
    stud["unreg_before_cutoff"] = (stud.date_unregistration <= CUTOFF).astype(int)
    stud.to_csv(f"{HERE}/students_all_raw.csv.gz", index=False)
    rules.to_csv(f"{HERE}/rules_per_presentation.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s; rows={len(stud)}", flush=True)


if __name__ == "__main__":
    main()
