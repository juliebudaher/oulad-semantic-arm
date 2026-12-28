"""Cache per-presentation first-use tables and per-resource features."""
import os, sys, pandas as pd, numpy as np
sys.path.insert(0, "./exp_baselines")
import oulad_pipeline as op
from run_baselines import PRESENTATIONS, CACHE
OUT = "./exp_chrono/cache"
os.makedirs(OUT, exist_ok=True)
feats = []
for p in PRESENTATIONS:
    df = op.load_oulad(f"{CACHE}/{p}", [p])
    df.to_parquet(f"{OUT}/{p}.parquet", index=False)
    n = df.sid.nunique()
    g = df.groupby(["id_site", "activity_type"]).agg(n_students=("sid", "nunique"), med_first=("first_day", "median"),
                                                     q25_first=("first_day", lambda x: x.quantile(.25)),
                                                     clicks=("clicks", "median")).reset_index()
    g["share"] = g.n_students / n
    g["pres"] = p
    feats.append(g)
    print(p, n, len(g), flush=True)
v = pd.read_csv("./OULAD/vle.csv")
v["pres"] = v.code_module + "_" + v.code_presentation
F = pd.concat(feats).merge(v[["id_site", "pres", "week_from", "week_to"]], on=["id_site", "pres"], how="left")
F.to_csv("./exp_chrono/resource_features.csv", index=False)
