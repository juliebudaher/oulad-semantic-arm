"""Split studentVle.csv once into one file per module-presentation so that each
worker only reads its own presentation. Each cache/<pres>/ folder holds the
filtered studentVle.csv plus symlinks to the original studentInfo.csv and vle.csv,
so the unmodified oulad_pipeline.load_oulad() can be used on it."""
import os, sys, time
import pandas as pd
SRC = "./OULAD"
OUT = "./exp_baselines/cache"
t = time.time()
svle = pd.read_csv(f"{SRC}/studentVle.csv")
for (m, p), g in svle.groupby(["code_module", "code_presentation"]):
    d = f"{OUT}/{m}_{p}"
    os.makedirs(d, exist_ok=True)
    g.to_csv(f"{d}/studentVle.csv", index=False)
    for f in ("studentInfo.csv", "vle.csv"):
        if not os.path.exists(f"{d}/{f}"):
            os.symlink(os.path.abspath(f"{SRC}/{f}"), f"{d}/{f}")
    print(m, p, len(g), flush=True)
print("total rows", len(svle), "seconds", round(time.time() - t, 1))
