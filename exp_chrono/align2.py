"""Step 1b: behavioural-fingerprint alignment with a ratio test, plus an independent
co-usage consistency check.

Fingerprint of a resource (computed on ALL students of its presentation, items with >=5 users):
  * CDF of first-use day over weekly bins (-5..40)     -> distance = mean |CDF_a - CDF_b| * 46 (approx. EMD in weeks)
  * share of students using it                         -> |logit diff|
  * log median clicks per user                         -> |diff|
cost = EMD_weeks + |dlogit share| + 0.5*|dlog clicks|, only within the same activity_type.
Matching: Hungarian within type; a pair is ACCEPTED ("unique") when it is a mutual nearest
neighbour and passes a ratio test (best cost <= RATIO * second best, on both sides) and cost <= MAXC.
Independent check (not used for matching): for accepted pairs, Spearman correlation between
pairwise co-usage lift (Jaccard) in train presentation and in test presentation, vs. the same
statistic for a random within-type permutation; and the order-match (id rank) agreement.
"""
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from align import PAIRS, F as FEAT, hungarian, cost_order

C = "./exp_chrono/cache"
BINS = np.arange(-5, 41)
RATIO, MAXC = 0.8, 2.0


def fingerprints(pres):
    df = pd.read_parquet(f"{C}/{pres}.parquet")
    n = df.sid.nunique()
    cnt = df.groupby("site").sid.nunique()
    df = df[df.site.isin(cnt[cnt >= 5].index)]
    wk = np.clip(df.first_day // 7, -5, 40)
    H = pd.crosstab(df.site, wk).reindex(columns=BINS, fill_value=0)
    cdf = (H.cumsum(axis=1).T / H.sum(axis=1)).T
    g = df.groupby("site").agg(share=("sid", "nunique"), clicks=("clicks", "median"), at=("activity_type", "first"))
    g["share"] = (g.share / n).clip(1e-3, 1 - 1e-3)
    g["logit"] = np.log(g.share / (1 - g.share))
    g["lclk"] = np.log1p(g.clicks)
    users = df.groupby("site").sid.apply(set)
    return g, cdf.loc[g.index], users, n


def cost(ga, ca, gb, cb):
    emd = np.abs(ca.to_numpy()[:, None, :] - cb.to_numpy()[None, :, :]).sum(-1)
    return emd + np.abs(ga.logit.to_numpy()[:, None] - gb.logit.to_numpy()[None, :]) \
        + 0.5 * np.abs(ga.lclk.to_numpy()[:, None] - gb.lclk.to_numpy()[None, :])


def match(ga, ca, gb, cb):
    acc, hung = {}, {}
    for t in sorted(set(ga["at"]) & set(gb["at"])):
        ia, ib = ga.index[ga["at"] == t], gb.index[gb["at"] == t]
        M = cost(ga.loc[ia], ca.loc[ia], gb.loc[ib], cb.loc[ib])
        r, c = linear_sum_assignment(M)
        for i, j in zip(r, c):
            hung[ia[i]] = ib[j]
            row = np.sort(M[i]); col = np.sort(M[:, j])
            mutual = M[i].argmin() == j and M[:, j].argmin() == i
            r_ok = (len(row) < 2 or row[0] <= RATIO * row[1]) and (len(col) < 2 or col[0] <= RATIO * col[1])
            if mutual and r_ok and M[i, j] <= MAXC:
                acc[ia[i]] = ib[j]
    return acc, hung


def cousage_consistency(mp, ua, na, ub, nb, rng=None, ga=None, gb=None):
    a = list(mp)
    if len(a) < 4:
        return np.nan
    if rng is not None:                       # random within-type permutation of the same accepted set
        b_by_t = {}
        for x in a:
            b_by_t.setdefault(ga.at[x, "at"], []).append(mp[x])
        perm = {}
        for t, bs in b_by_t.items():
            xs = [x for x in a if ga.at[x, "at"] == t]
            bs = list(rng.permutation(bs))
            perm.update(dict(zip(xs, bs)))
        mp = perm
    xs, ys = [], []
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            p, q = a[i], a[j]
            xs.append(len(ua[p] & ua[q]) * na / (len(ua[p]) * len(ua[q])))
            ys.append(len(ub[mp[p]] & ub[mp[q]]) * nb / (len(ub[mp[p]]) * len(ub[mp[q]])))
    return spearmanr(xs, ys)[0]


if __name__ == "__main__":
    rows, maps = [], []
    rng = np.random.default_rng(0)
    for m, pa, pb, kind in PAIRS:
        ga, ca, ua, na = fingerprints(f"{m}_{pa}")
        gb, cb, ub, nb = fingerprints(f"{m}_{pb}")
        acc, hung = match(ga, ca, gb, cb)
        A = FEAT[FEAT.pres == f"{m}_{pa}"].reset_index(drop=True)
        B = FEAT[FEAT.pres == f"{m}_{pb}"].reset_index(drop=True)
        order = {f"site_{a}": f"site_{b}" for a, b in hungarian(A, B, cost_order).items()}
        coh = cousage_consistency(acc, ua, na, ub, nb)
        coh_all = cousage_consistency(hung, ua, na, ub, nb)
        rnd = np.nanmean([cousage_consistency(acc, ua, na, ub, nb, rng, ga, gb) for _ in range(20)])
        rnd_all = np.nanmean([cousage_consistency(hung, ua, na, ub, nb, rng, ga, gb) for _ in range(5)])
        row = dict(module=m, train=pa, test=pb, kind=kind, n_res_train=len(ga), n_res_test=len(gb),
                   n_hungarian=len(hung), n_accepted=len(acc), share_test_res_accepted=len(acc) / len(gb),
                   order_agrees_with_accepted=np.mean([order.get(a) == b for a, b in acc.items()]) if acc else np.nan,
                   cousage_rho_accepted=coh, cousage_rho_accepted_randperm=rnd,
                   cousage_rho_all_hungarian=coh_all, cousage_rho_all_randperm=rnd_all)
        rows.append(row)
        for a, b in acc.items():
            maps.append(dict(module=m, train=pa, test=pb, site_train=a, site_test=b, activity_type=ga.at[a, "at"]))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv("./exp_chrono/alignment_quality_fingerprint.csv", index=False)
    pd.DataFrame(maps).to_csv("./exp_chrono/alignment_map_fingerprint.csv", index=False)
