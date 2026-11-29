"""Save the TBox and build/measure the knowledge graph for some presentations."""
import json
import sys
import time

import pandas as pd

import oulad_pipeline as op
from ontology import SUPERCLASS, class_name, tbox, build_kg

CACHE = "./exp_semantic/cache"

if __name__ == "__main__":
    t = tbox()
    t.serialize("ontology/oulad_edu_tbox.ttl", format="turtle")
    t.serialize("ontology/oulad_edu_tbox.owl", format="xml")
    pd.DataFrame([{"activity_type": k, "ontology_class": class_name(k), "super_class": v}
                  for k, v in SUPERCLASS.items()]).to_csv("ontology/activity_type_mapping.csv", index=False)
    rows = []
    for pres in sys.argv[1:] or ["AAA_2013J"]:
        t0 = time.time()
        df = op.load_oulad(f"{CACHE}/{pres}", [pres])
        load = time.time() - t0
        g, st = build_kg(pres, df)
        st["load_seconds"] = round(load, 2)
        t1 = time.time()
        g.serialize(f"ontology/kg_{pres}.ttl", format="turtle")
        st["serialize_seconds"] = round(time.time() - t1, 2)
        print(json.dumps(st, indent=1))
        rows.append(st)
    pd.DataFrame(rows).to_csv("kg_stats.csv", index=False)
