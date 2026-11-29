"""Summary table, agreement with the SPARQL-Oxigraph reference, and figure."""
import gzip, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv("bench_controlled.csv")
df = df[[c for c in df.columns if "vs_oxigraph" not in c]]
df["N"] = df.N.astype(str); df["S"] = df.S.astype(str)
ok = df[df.status == "ok"].copy()
def pairs(a, p, n, s, r):
    with gzip.open(f"out/{a}_{p}_{n}_{s}_{int(r)}.json.gz", "rt") as f: return {tuple(x) for x in json.load(f)}
ref = {}
prec, rec = [], []
for r in ok.itertuples():
    k = (r.presentation, r.N, r.S)
    if k not in ref:
        o = ok[(ok.approach == "sparql_oxigraph") & (ok.presentation == r.presentation) & (ok.N == r.N) & (ok.S == r.S)]
        ref[k] = pairs("sparql_oxigraph", *k, o.rep.iloc[0]) if len(o) else None
    if ref[k] is None: prec.append(np.nan); rec.append(np.nan); continue
    P = pairs(r.approach, r.presentation, r.N, r.S, r.rep); R = ref[k]
    prec.append(len(P & R) / len(P) if P else float(not R)); rec.append(len(P & R) / len(R) if R else float(not P))
ok["precision_vs_oxigraph"], ok["recall_vs_oxigraph"] = prec, rec
df = df.merge(ok[["approach", "presentation", "N", "S", "rep", "precision_vs_oxigraph", "recall_vs_oxigraph"]],
              on=["approach", "presentation", "N", "S", "rep"], how="left")
df.to_csv("bench_controlled.csv", index=False)
q = lambda x, p: np.percentile(x, p) if len(x) else np.nan
rows = []
for (a, p, n, s), g in df.groupby(["approach", "presentation", "N", "S"], sort=False):
    o = g[g.status == "ok"]; t = o.reasoning_s.values
    run = g[g.status.isin(["ok", "timeout"]) | g.status.str.startswith("error")]
    rows.append(dict(approach=a, presentation=p, N=n, S=s, n_rules=g.n_rules.iloc[0], n_students=g.n_students.iloc[0],
                     reps_ok=len(o), timeouts=int((g.status == "timeout").sum()), errors=int(g.status.str.startswith("error").sum()),
                     reps_run=len(run), skipped=bool((g.status == "skipped_after_timeout").any()),
                     median_reasoning_s=q(t, 50), iqr_reasoning_s=q(t, 75) - q(t, 25), min_s=t.min() if len(t) else np.nan,
                     max_s=t.max() if len(t) else np.nan, cv_pct=100 * t.std(ddof=1) / t.mean() if len(t) > 1 and t.mean() > 0 else np.nan,
                     median_load_s=o.load_s.median(), median_peak_rss_tree_mb=o.peak_rss_tree_mb.median(),
                     peak_rss_tree_mb_timeout=g[g.status == "timeout"].peak_rss_tree_mb.max(),
                     n_pairs=o.n_pairs.median(), precision_vs_oxigraph=o.precision_vs_oxigraph.min(),
                     recall_vs_oxigraph=o.recall_vs_oxigraph.min(), equal_python_ref=bool(o.equal_python_ref.all()) if len(o) else np.nan))
S = pd.DataFrame(rows); S.to_csv("bench_summary.csv", index=False)
# timeout rate per approach over the cells actually run (+ skipped counted separately)
tr = df.groupby("approach")[["status"]].apply(lambda g: pd.Series(dict(
    runs=int(g.status.isin(["ok", "timeout"]).sum()), timeouts=int((g.status == "timeout").sum()),
    cells_skipped=int((g.status == "skipped_after_timeout").sum())))); tr["timeout_rate_runs"] = tr.timeouts / tr.runs
tr.to_csv("timeout_rates.csv"); print(tr)
# figure
lab = {"owl_hermit": "OWL DL, HermiT", "owl_pellet": "OWL DL, Pellet", "swrl_pellet": "SWRL, Pellet",
       "shacl_pyshacl": "SHACL-AF, pySHACL", "sparql_rdflib": "SPARQL, rdflib", "sparql_oxigraph": "SPARQL, Oxigraph"}
col = {"owl_hermit": "#0072B2", "owl_pellet": "#56B4E9", "swrl_pellet": "#CC79A7", "shacl_pyshacl": "#E69F00",
       "sparql_rdflib": "#D55E00", "sparql_oxigraph": "#009E73"}
mk = {"owl_hermit": "o", "owl_pellet": "s", "swrl_pellet": "D", "shacl_pyshacl": "^", "sparql_rdflib": "v", "sparql_oxigraph": "P"}
pres = [p for p in ["AAA_2013J", "DDD_2013J", "BBB_2014J"] if p in set(S.presentation)]
Ss = [x for x in ["50", "200", "all"] if (S.S == x).any()]
fig, axes = plt.subplots(len(pres), len(Ss), figsize=(5.2 * len(Ss), 4.2 * len(pres)), sharey=True, sharex=True, squeeze=False)
for i, p in enumerate(pres):
    for j, s in enumerate(Ss):
        ax = axes[i, j]; sub = S[(S.presentation == p) & (S.S == s)]
        for a in lab:
            d = sub[(sub.approach == a)].sort_values("n_rules")
            ok_ = d[d.reps_ok > 0]
            if len(ok_):
                lo = ok_.median_reasoning_s - ok_.min_s; hi = ok_.max_s - ok_.median_reasoning_s
                ax.errorbar(ok_.n_rules, ok_.median_reasoning_s, yerr=[lo, hi], color=col[a], marker=mk[a], ms=5, lw=1.6, capsize=2, label=lab[a])
            to = d[d.timeouts > 0]
            if len(to): ax.scatter(to.n_rules, [300] * len(to), marker="x", s=60, color=col[a], zorder=5)
        ax.axhline(300, color="grey", ls="--", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([50, 100, 250, 500, 1000, 6634]); ax.set_xticklabels(["50", "100", "250", "500", "1000", "6634\n(all)"]); ax.minorticks_off()
        nst = sub.n_students.iloc[0] if len(sub) else s
        ax.set_title(f"{p}, S = {nst} students", fontsize=10); ax.grid(alpha=0.3, which="both", lw=0.4)
        if i == len(pres) - 1: ax.set_xlabel("Number of rules N (top-N by confidence)")
        if j == 0: ax.set_ylabel("Reasoning time (s), median")
h, l = axes[0, 0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h.append(Line2D([], [], color="k", marker="x", ls="")); l.append("timeout (300 s)")
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("bench_scaling.png", dpi=200)
