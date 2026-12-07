"""Ontology-enhanced ARM recommender (rec_semantic) for the journal extension of the INFUS 2025 paper.

Pipeline (pre-specified, see README.md):
  1. specific rules  : site -> site, FP-Growth-equivalent pair mining on successful train
                       students (support 0.05, conf 0.7, lift 1.2, max_len 2).
  2. generalised rules: Srikant & Agrawal (1995) style mining on transactions extended
                       with the ancestors of every resource (activity type, super-class);
                       rules with a type/class on either side are "generalised".
  3. pruning          : a rule X -> c is dropped when a more general rule Y -> c exists
                       (Y a subset of X, or Y obtained from X by replacing items with ancestors)
                       whose confidence >= conf(X -> c).
  4. ranking          : tier 1 specific rules (conf, lift); tier 2 generalised-antecedent
                       rules with resource consequent (conf, lift); tier 3 class-consequent
                       rules -> unused resources of that class (conf, lift, week preference,
                       popularity among successful train students).
  5. closed world     : never recommend a resource the student already used.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ontology import ANCESTORS, SUPERCLASS, label_of

# ---------------------------------------------------------------------------
# mining
# ---------------------------------------------------------------------------

def mine_pairs(transactions: dict, min_support: float, min_conf: float, min_lift: float,
               allowed=None) -> pd.DataFrame:
    """Exact equivalent of oulad_pipeline.mine_rules(max_len=2) (FP-Growth + single-consequent
    rules), computed with a co-occurrence matrix. Returns columns antecedent, consequent,
    support, confidence, lift (antecedent is a single item)."""
    items = sorted({i for t in transactions.values() for i in t})
    idx = {i: j for j, i in enumerate(items)}
    n = len(transactions)
    M = np.zeros((n, len(items)), dtype=np.float64)
    for r, t in enumerate(transactions.values()):
        M[r, [idx[i] for i in t]] = 1.0
    co = (M.T @ M) / n
    s = np.diag(co).copy()
    np.fill_diagonal(co, 0.0)
    eps = 1e-12
    ok = (co >= min_support - eps)
    conf = np.divide(co, s[:, None], out=np.zeros_like(co), where=s[:, None] > 0)
    lift = np.divide(conf, s[None, :], out=np.zeros_like(co), where=s[None, :] > 0)
    ok &= (conf >= min_conf - eps) & (lift >= min_lift - eps)
    a, c = np.nonzero(ok)
    df = pd.DataFrame({"antecedent": [items[i] for i in a], "consequent": [items[j] for j in c],
                       "support": co[a, c].astype(float), "confidence": conf[a, c].astype(float),
                       "lift": lift[a, c].astype(float),
                       "ante_support": s[a].astype(float)})
    if allowed is not None:
        df = df[[allowed(x, y) for x, y in zip(df.antecedent, df.consequent)]]
    return df.reset_index(drop=True)


def count_len3_rules(transactions: dict, min_support, min_conf, min_lift):
    """Statistic only: number of max_len=3 rules (2-item antecedent) and how many survive
    subset-redundancy pruning. Used to show the effect of pruning for longer rules."""
    items = sorted({i for t in transactions.values() for i in t})
    idx = {i: j for j, i in enumerate(items)}
    n = len(transactions)
    M = np.zeros((n, len(items)), dtype=bool)
    for r, t in enumerate(transactions.values()):
        M[r, [idx[i] for i in t]] = True
    Mf = M.astype(np.float32)
    co = (Mf.T @ Mf) / n
    s = np.diag(co).copy()
    pairs = [(i, j) for i in range(len(items)) for j in range(i + 1, len(items)) if co[i, j] >= min_support]
    n2 = 0
    n2_kept = 0
    for i, j in pairs:
        both = M[:, i] & M[:, j]
        sij = co[i, j]
        tri = (both.astype(np.float32) @ Mf) / n
        for c in np.nonzero(tri >= min_support)[0]:
            if c in (i, j):
                continue
            cf = tri[c] / sij
            if cf >= min_conf and cf / s[c] >= min_lift:
                n2 += 1
                # more general rules: {i}->c, {j}->c (and {}->c, conf=s[c] < conf since lift>1)
                if max(co[i, c] / s[i], co[j, c] / s[j]) < cf - 1e-12:
                    n2_kept += 1
    return n2, n2_kept


def extend(items: set, types: dict) -> set:
    out = set(items)
    for i in items:
        out |= set(ANCESTORS[types[i]])
    return out


def is_general(x: str) -> bool:
    return x.startswith("T:") or x.startswith("S:")


def ancestors_of_item(x: str, types: dict) -> list:
    if is_general(x):
        if x.startswith("T:"):
            return [f"S:{SUPERCLASS[x[2:]]}"]
        return []
    return list(ANCESTORS[types[x]])


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class SemanticModel:
    def __init__(self, train: dict, types: dict, week: dict, cfg: dict):
        """train: sid -> set of sites (already outcome-filtered by the caller)."""
        self.types, self.week, self.cfg = types, week, cfg
        sup, conf, lift = cfg["min_support"], cfg["min_conf"], cfg["min_lift"]
        self.specific = mine_pairs(train, sup, conf, lift)
        if cfg.get("union_train") is not None:
            # validation-selected extension: add rules mined from ALL train students for
            # (antecedent, consequent) pairs that the success-only mining did not produce
            extra = mine_pairs(cfg["union_train"], sup, conf, lift)
            have = set(zip(self.specific.antecedent, self.specific.consequent))
            extra = extra[[(a, c) not in have for a, c in zip(extra.antecedent, extra.consequent)]]
            self.specific = pd.concat([self.specific, extra], ignore_index=True)
        self.n_specific = len(self.specific)
        self.pop = defaultdict(int)
        for t in train.values():
            for i in t:
                self.pop[i] += 1
        self.gen = pd.DataFrame(columns=self.specific.columns)
        if cfg.get("hierarchy", True):
            ext = {s: extend(t, types) for s, t in train.items()}
            g = mine_pairs(ext, sup, conf, cfg.get("gen_min_lift", lift),
                           allowed=lambda a, c: (is_general(a) or is_general(c))
                           and c not in ancestors_of_item(a, types)
                           and a not in ancestors_of_item(c, types))
            # generalised rules with a resource consequent keep the specific lift threshold;
            # gen_min_lift only relaxes class-level consequents
            g = g[is_general_series(g.consequent) | (g.lift >= lift - 1e-12)]
            self.gen = g.reset_index(drop=True)
        # pruning of specific rules
        if cfg.get("prune", True):
            self.specific = self._prune(self.specific)
        self.n_pruned = len(self.specific)
        self._index()

    def _prune(self, rules):
        gen_conf = {}
        for a, c, cf in zip(self.gen.antecedent, self.gen.consequent, self.gen.confidence):
            gen_conf[(a, c)] = max(cf, gen_conf.get((a, c), 0))
        keep = []
        for a, c, cf, sc in zip(rules.antecedent, rules.consequent, rules.confidence, rules.lift):
            # subset of antecedent: {} -> c has confidence supp(c) = cf/lift < cf  (lift>=1.2)
            redundant = (cf / sc) >= cf - 1e-12
            for g in ancestors_of_item(a, self.types):
                if gen_conf.get((g, c), -1) >= cf - 1e-12:
                    redundant = True
            keep.append(not redundant)
        return rules[keep].reset_index(drop=True)

    def _index(self):
        self.by_ante_spec = defaultdict(list)
        for r in self.specific.itertuples(index=False):
            self.by_ante_spec[r.antecedent].append(r)
        self.by_ante_gen_item = defaultdict(list)
        self.by_ante_gen_class = defaultdict(list)
        for r in self.gen.itertuples(index=False):
            (self.by_ante_gen_class if is_general(r.consequent) else self.by_ante_gen_item)[r.antecedent].append(r)
        self.members = defaultdict(list)          # class item -> resources
        for site, t in self.types.items():
            if site in self.pop:
                for anc in ANCESTORS[t]:
                    self.members[anc].append(site)

    # -----------------------------------------------------------------------
    def recommend(self, inp: set, k: int, cutoff_day: int, closure=True, ranking=True,
                  week_pref=False, rng=None, explain=False):
        ext = extend(inp, self.types)
        cand = {}          # item -> (tier key tuple, explanation rule)

        def offer(item, key, rule):
            if closure and item in inp:
                return
            if item not in cand or key > cand[item][0]:
                cand[item] = (key, rule)

        for a in inp:
            for r in self.by_ante_spec.get(a, ()):
                offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
        if self.cfg.get("hierarchy", True):
            for a in ext:
                for r in self.by_ante_gen_item.get(a, ()):
                    offer(r.consequent, (3, r.confidence, r.lift, 0, 0), r)
            cw = cutoff_day // 7
            if len(cand) < k:
                for a in ext:
                    for r in self.by_ante_gen_class.get(a, ()):
                        for site in self.members[r.consequent]:
                            wk = self.week.get(site)
                            wb = 1 if (week_pref and wk is not None and cw <= wk <= cw + 3) else 0
                            offer(site, (1, r.confidence, r.lift, wb, self.pop[site]), r)
        items = list(cand)
        if ranking:
            items.sort(key=lambda i: (cand[i][0], -int(i.split("_")[1])), reverse=True)
        else:                     # ablation: random order among fired candidates
            items.sort()
            rng.shuffle(items)
        items = items[:k]
        if explain:
            return items, [self.explain(i, cand[i][1]) for i in items]
        return items

    def explain(self, item, r):
        t = self.types[item]
        path = f"{item} is a {label_of(t)}, a {SUPERCLASS[t]}, a LearningResource"
        a = r.antecedent
        a_txt = a if not is_general(a) else f"a {label_of(a[2:]) if a.startswith('T:') else a[2:]}"
        if is_general(r.consequent):
            c = r.consequent
            c_txt = label_of(c[2:]) if c.startswith("T:") else c[2:]
            return (f"Students who succeeded and used {a_txt} also used a {c_txt} "
                    f"(confidence {r.confidence:.2f}, lift {r.lift:.2f}); {path}; "
                    f"it is the most used unused {c_txt} among successful students")
        return (f"Students who succeeded and used {a_txt} also used {item} "
                f"(confidence {r.confidence:.2f}, lift {r.lift:.2f}); {path}")


def is_general_series(s):
    return s.str.startswith("T:") | s.str.startswith("S:")
