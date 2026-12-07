"""Generate a small synthetic dataset with OULAD's file layout, for testing
oulad_pipeline.py before the real data is downloaded. Not for results."""

import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_oulad"
rng = np.random.default_rng(0)
types = ["oucontent", "resource", "url", "quiz", "forumng", "glossary", "subpage", "homepage"]
mod, pres = "AAA", "2013J"

n_sites = 120
vle = pd.DataFrame({"id_site": range(1000, 1000 + n_sites), "code_module": mod,
                    "code_presentation": pres,
                    "activity_type": rng.choice(types, n_sites),
                    "week_from": np.nan, "week_to": np.nan})
# Each site belongs to a week of the course; students tend to follow that order.
site_day = dict(zip(vle.id_site, rng.integers(0, 200, n_sites)))

n_students = 600
ability = rng.uniform(0, 1, n_students)
info = pd.DataFrame({"id_student": range(1, n_students + 1), "code_module": mod,
                     "code_presentation": pres,
                     "final_result": np.where(ability > 0.6, "Pass",
                                     np.where(ability > 0.85, "Distinction",
                                     np.where(ability > 0.3, "Fail", "Withdrawn")))})

rows = []
for sid, a in zip(info.id_student, ability):
    for site, day in site_day.items():
        if rng.random() < 0.15 + 0.6 * a * (1 - day / 400):
            d = int(day + rng.integers(-5, 15))
            rows.append((mod, pres, sid, site, d, int(rng.integers(1, 10))))
svle = pd.DataFrame(rows, columns=["code_module", "code_presentation", "id_student",
                                   "id_site", "date", "sum_click"])

import os
os.makedirs(out, exist_ok=True)
vle.to_csv(f"{out}/vle.csv", index=False)
info.to_csv(f"{out}/studentInfo.csv", index=False)
svle.to_csv(f"{out}/studentVle.csv", index=False)
print(f"wrote {len(svle)} interactions to {out}/")
