"""Step 1: can resources (id_site) be aligned across presentations of a module?

id_site values are never shared (checked below), so we test surrogate keys:
  meta   : (activity_type, week_from, week_to)   -- only where vle.csv has weeks
  timing : within activity_type, Hungarian matching on |median first-use day diff|
  order  : within activity_type, Hungarian matching on |normalised id_site rank diff|
           (id_site numbers are allocated in course-site creation order)
  combo  : within activity_type, Hungarian on |d med_first|/14 + |d rank|*4 + |d logit share|/2 ...
Accepted ("uniquely matched") pairs for the mapping used in Step 2 = pairs on which the two
independent signals agree: order-match == timing-match (mutual), within the same type.
"""
import itertools, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, pearsonr

F = pd.read_csv("./exp_chrono/resource_features.csv")
F = F[F.n_students >= 5]                      # same rare-item filter as the pipeline
F["rank"] = F.sort_values("id_site").groupby(["pres", "activity_type"]).cumcount()
F["ntype"] = F.groupby(["pres", "activity_type"]).id_site.transform("size")
F["rnorm"] = np.where(F.ntype > 1, F["rank"] / (F.ntype - 1).clip(lower=1), 0.5)

YEAR_TO_YEAR = [("AAA", "2013J", "2014J"), ("BBB", "2013B", "2014B"), ("BBB", "2013J", "2014J"),
                ("DDD", "2013B", "2014B"), ("DDD", "2013J", "2014J"), ("EEE", "2013J", "2014J"),
                ("FFF", "2013B", "2014B"), ("FFF", "2013J", "2014J"), ("GGG", "2013J", "2014J")]
ADJACENT = [("BBB", "2013B", "2013J"), ("BBB", "2014B", "2014J"), ("CCC", "2014B", "2014J"),
            ("DDD", "2013B", "2013J"), ("DDD", "2014B", "2014J"), ("EEE", "2014B", "2014J"),
            ("FFF", "2013B", "2013J"), ("FFF", "2014B", "2014J"), ("GGG", "2014B", "2014J")]
PAIRS = [(m, a, b, "year_to_year") for m, a, b in YEAR_TO_YEAR] + [(m, a, b, "adjacent_B_to_J") for m, a, b in ADJACENT]


def hungarian(A, B, cost_fn, max_cost=np.inf):
    out = {}
    for t in sorted(set(A.activity_type) & set(B.activity_type)):
        a, b = A[A.activity_type == t], B[B.activity_type == t]
        C = cost_fn(a, b)
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if C[i, j] <= max_cost:
                out[a.id_site.iloc[i]] = b.id_site.iloc[j]
    return out


def d(a, b, col):
    return np.abs(a[col].to_numpy()[:, None] - b[col].to_numpy()[None, :])


cost_timing = lambda a, b: d(a, b, "med_first")
cost_order = lambda a, b: d(a, b, "rnorm")


def quality(mp, A, B):
    if len(mp) < 3:
        return dict(n=len(mp), spearman_share=np.nan, mad_share=np.nan)
    sa = A.set_index("id_site").share; sb = B.set_index("id_site").share
    x = sa.loc[list(mp)].to_numpy(); y = sb.loc[list(mp.values())].to_numpy()
    return dict(n=len(mp), spearman_share=spearmanr(x, y)[0], pearson_share=pearsonr(x, y)[0],
                mad_share=np.mean(np.abs(x - y)))


def random_baseline(A, B, reps=50, seed=0):
    rng = np.random.default_rng(seed); rs = []
    for _ in range(reps):
        mp = {}
        for t in sorted(set(A.activity_type) & set(B.activity_type)):
            a, b = A[A.activity_type == t].id_site.to_numpy(), B[B.activity_type == t].id_site.to_numpy()
            b = rng.permutation(b)
            mp.update(dict(zip(a[:len(b)], b[:len(a)])))
        rs.append(quality(mp, A, B)["spearman_share"])
    return np.nanmean(rs)


def align_pair(m, pa, pb):
    A = F[F.pres == f"{m}_{pa}"].reset_index(drop=True)
    B = F[F.pres == f"{m}_{pb}"].reset_index(drop=True)
    timing = hungarian(A, B, cost_timing)
    order = hungarian(A, B, cost_order)
    agree = {a: b for a, b in timing.items() if order.get(a) == b}
    # meta key (activity_type, week_from, week_to), unique on both sides
    def key(df):
        k = df.dropna(subset=["week_from"]).copy()
        k["k"] = list(zip(k.activity_type, k.week_from, k.week_to))
        return k[~k.k.duplicated(keep=False)].set_index("k").id_site
    ka, kb = key(A), key(B)
    meta = {ka[k]: kb[k] for k in set(ka.index) & set(kb.index)}
    return A, B, dict(timing=timing, order=order, agree=agree, meta=meta)


if __name__ == "__main__":
    v = pd.read_csv("./OULAD/vle.csv"); v["pres"] = v.code_module + "_" + v.code_presentation
    ids = v.groupby("pres").id_site.apply(set)
    rows, maps = [], []
    for m, pa, pb, kind in PAIRS:
        A, B, mp = align_pair(m, pa, pb)
        n_types_same = (A.activity_type.value_counts().sort_index()
                        .equals(B.activity_type.value_counts().sort_index()))
        row = dict(module=m, train=pa, test=pb, kind=kind,
                   id_overlap_raw=len(ids[f"{m}_{pa}"] & ids[f"{m}_{pb}"]),
                   n_res_train=len(A), n_res_test=len(B),
                   type_counts_identical=n_types_same,
                   n_with_weeks_train=int(A.week_from.notna().sum()), n_with_weeks_test=int(B.week_from.notna().sum()),
                   meta_unique_matches=len(mp["meta"]),
                   timing_order_agree=len(mp["agree"]),
                   share_test_res_aligned=len(mp["agree"]) / len(B),
                   timing_vs_order_agreement=len(mp["agree"]) / max(len(mp["timing"]), 1),
                   meta_vs_agree_consistent=(sum(mp["agree"].get(a) == b for a, b in mp["meta"].items()) / len(mp["meta"])) if mp["meta"] else np.nan,
                   spearman_share_random=random_baseline(A, B))
        for name in ("timing", "order", "agree", "meta"):
            q = quality(mp[name], A, B)
            row[f"spearman_share_{name}"] = q["spearman_share"]
            row[f"mad_share_{name}"] = q["mad_share"]
        rows.append(row)
        for a, b in mp["agree"].items():
            maps.append(dict(module=m, train=pa, test=pb, site_train=f"site_{a}", site_test=f"site_{b}"))
        print(m, pa, pb, len(mp["agree"]), "/", len(B), f"agree={row['timing_vs_order_agreement']:.2f}",
              f"rho agree={row['spearman_share_agree']:.2f} timing={row['spearman_share_timing']:.2f} "
              f"order={row['spearman_share_order']:.2f} rand={row['spearman_share_random']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv("./exp_chrono/alignment_quality.csv", index=False)
    pd.DataFrame(maps).to_csv("./exp_chrono/alignment_map.csv", index=False)
