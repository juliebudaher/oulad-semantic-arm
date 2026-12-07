import sys, numpy as np, pandas as pd
sys.path.insert(0, "./exp_semantic")      # semrec, ontology, unmodified oulad_pipeline copy
import oulad_pipeline as op
import semrec
from ontology import site_types

C = "./exp_chrono/cache"
SUP, CONF = 0.05, 0.7
K = 10


def load(pres):
    return pd.read_parquet(f"{C}/{pres}.parquet")


def arm_recs(rules, test_input, k=K):
    """Plain ARM, max_len 2: score = best (confidence, lift) among firing rules; closed world."""
    by = {}
    for a, c, cf, lf in zip(rules.antecedent, rules.consequent, rules.confidence, rules.lift):
        by.setdefault(a, []).append((c, cf, lf))
    out = {}
    for s, inp in test_input.items():
        sc = {}
        for a in inp:
            for c, cf, lf in by.get(a, ()):
                if c not in inp and (cf, lf) > sc.get(c, (-1, -1)):
                    sc[c] = (cf, lf)
        out[s] = sorted(sc, key=sc.get, reverse=True)[:k]
    return out


def pop_recs(train, test_input, k=K):
    sp = op.Split(train, test_input, {}, set())
    return op.rec_popularity(sp, k)


def knn_recs(train, test_input, universe, k=K):
    sp = op.Split(train, test_input, {}, set(universe))
    return op.rec_itemknn(sp, k)


def sem_recs(train_success, test_input, types, week, cutoff, k=K):
    m = semrec.SemanticModel(train_success, types, week, dict(min_support=SUP, min_conf=CONF, min_lift=0.0))
    return {s: m.recommend(i, k, cutoff) for s, i in test_input.items()}


def metrics(recs, truth, k=K):
    pu = op.per_user_metrics(recs, truth, k)
    pu.columns = ["P", "R", "NDCG", "Hit", "has_rec"]
    return pu
