"""Educational ontology (TBox) and knowledge-graph (ABox) construction for OULAD.

Namespace: https://w3id.org/oulad-edu#  (prefix edu:)
"""
from __future__ import annotations

import time
from collections import Counter

import pandas as pd
from rdflib import BNode, Graph, Literal, Namespace, OWL, RDF, RDFS, XSD
from rdflib.collection import Collection

EDU = Namespace("https://w3id.org/oulad-edu#")
DATA = "./OULAD"

# activity type (vle.csv) -> pedagogical super-class; rationale in README.md
SUPERCLASS = {
    # content to read / consult
    "oucontent": "ContentResource", "resource": "ContentResource", "page": "ContentResource",
    "subpage": "ContentResource", "url": "ContentResource", "glossary": "ContentResource",
    "dataplus": "ContentResource", "folder": "ContentResource", "dualpane": "ContentResource",
    "htmlactivity": "ContentResource",
    # self-assessment / practice activities that give feedback
    "quiz": "InteractiveActivity", "externalquiz": "InteractiveActivity",
    "questionnaire": "InteractiveActivity", "repeatactivity": "InteractiveActivity",
    # communication and collaboration
    "forumng": "CommunicationActivity", "oucollaborate": "CommunicationActivity",
    "ouwiki": "CommunicationActivity", "ouelluminate": "CommunicationActivity",
    "sharedsubpage": "CommunicationActivity",
    # navigation
    "homepage": "NavigationResource",
    "unknown": "ContentResource",
}

LABELS = {
    "oucontent": "OUContent", "resource": "Resource", "page": "Page", "subpage": "Subpage",
    "url": "URL", "glossary": "Glossary", "dataplus": "DataPlus", "folder": "Folder",
    "dualpane": "DualPane", "htmlactivity": "HtmlActivity", "quiz": "Quiz",
    "externalquiz": "ExternalQuiz", "questionnaire": "Questionnaire",
    "repeatactivity": "RepeatActivity", "forumng": "Forum", "oucollaborate": "OUCollaborate",
    "ouwiki": "Wiki", "ouelluminate": "OUElluminate", "sharedsubpage": "SharedSubpage",
    "homepage": "Homepage", "unknown": "UnknownResource",
}
# class name used in the ontology for an activity type (suffix avoids clash with e.g. "Resource")
def label_of(t: str) -> str:
    return LABELS.get(t, t.capitalize())


def class_name(t: str) -> str:
    return LABELS.get(t, t.capitalize()) + "Activity" if t == "resource" else LABELS.get(t, t.capitalize())


ANCESTORS = {t: (f"T:{t}", f"S:{s}") for t, s in SUPERCLASS.items()}


def tbox() -> Graph:
    g = Graph()
    g.bind("edu", EDU)
    g.bind("owl", OWL)
    o = EDU["ontology"]
    g.add((o, RDF.type, OWL.Ontology))
    g.add((o, RDFS.comment, Literal("Educational ontology for ontology-enhanced association rule "
                                    "mining on OULAD (MDPI Computers extension of INFUS 2025).")))
    for c in ["Student", "Module", "Presentation", "LearningResource", "Assessment",
              "AssessmentSubmission", "Interaction", "Recommendation", "FinalResult", "Week"]:
        g.add((EDU[c], RDF.type, OWL.Class))
    for s in sorted(set(SUPERCLASS.values())):
        g.add((EDU[s], RDF.type, OWL.Class))
        g.add((EDU[s], RDFS.subClassOf, EDU.LearningResource))
    for t, s in SUPERCLASS.items():
        c = EDU[class_name(t)]
        g.add((c, RDF.type, OWL.Class))
        g.add((c, RDFS.subClassOf, EDU[s]))
        g.add((c, RDFS.label, Literal(label_of(t))))
        g.add((c, EDU.ouladActivityType, Literal(t)))
    # disjoint super-classes
    sup = sorted(set(SUPERCLASS.values()))
    adj = BNode()
    g.add((adj, RDF.type, OWL.AllDisjointClasses))
    lst = BNode()
    Collection(g, lst, [EDU[s] for s in sup])
    g.add((adj, OWL.members, lst))
    for c in ["TMA", "CMA", "Exam"]:
        g.add((EDU[c], RDF.type, OWL.Class))
        g.add((EDU[c], RDFS.subClassOf, EDU.Assessment))
    for r in ["Pass", "Distinction", "Fail", "Withdrawn"]:
        g.add((EDU[r], RDF.type, EDU.FinalResult))
        g.add((EDU[r], RDF.type, OWL.NamedIndividual))
    g.add((EDU.SuccessfulStudent, RDF.type, OWL.Class))
    g.add((EDU.SuccessfulStudent, RDFS.subClassOf, EDU.Student))
    succ = BNode()
    g.add((EDU.SuccessfulStudent, OWL.equivalentClass, succ))
    inter = BNode()
    Collection(g, inter, [EDU.Student, _has_value_union(g)])
    g.add((succ, RDF.type, OWL.Class))
    g.add((succ, OWL.intersectionOf, inter))
    obj = {
        "enrolledIn": ("Student", "Presentation"), "ofModule": ("Presentation", "Module"),
        "offeredIn": ("LearningResource", "Presentation"), "usedResource": ("Student", "LearningResource"),
        "hasInteraction": ("Student", "Interaction"), "onResource": ("Interaction", "LearningResource"),
        "hasFinalResult": ("Student", "FinalResult"), "hasSubmission": ("Student", "AssessmentSubmission"),
        "submittedFor": ("AssessmentSubmission", "Assessment"), "assessmentOf": ("Assessment", "Presentation"),
        "recommendedResource": ("Student", "LearningResource"),
    }
    for p, (d, r) in obj.items():
        g.add((EDU[p], RDF.type, OWL.ObjectProperty))
        g.add((EDU[p], RDFS.domain, EDU[d]))
        g.add((EDU[p], RDFS.range, EDU[r]))
    g.add((EDU.hasFinalResult, RDF.type, OWL.FunctionalProperty))
    dat = {"weekFrom": ("LearningResource", XSD.integer), "weekTo": ("LearningResource", XSD.integer),
           "firstDay": ("Interaction", XSD.integer), "totalClicks": ("Interaction", XSD.integer),
           "score": ("AssessmentSubmission", XSD.double), "dueDay": ("Assessment", XSD.integer),
           "weight": ("Assessment", XSD.double), "lengthDays": ("Presentation", XSD.integer),
           "ouladId": ("Student", XSD.string)}
    for p, (d, r) in dat.items():
        g.add((EDU[p], RDF.type, OWL.DatatypeProperty))
        g.add((EDU[p], RDFS.domain, EDU[d]))
        g.add((EDU[p], RDFS.range, r))
    for p in ["ruleConfidence", "ruleLift", "ruleSupport", "ruleAntecedent", "ruleConsequent",
              "ouladActivityType"]:
        g.add((EDU[p], RDF.type, OWL.AnnotationProperty))
    return g


def _has_value_union(g):
    u = BNode()
    g.add((u, RDF.type, OWL.Class))
    lst = BNode()
    rs = []
    for r in ["Pass", "Distinction"]:
        b = BNode()
        g.add((b, RDF.type, OWL.Restriction))
        g.add((b, OWL.onProperty, EDU.hasFinalResult))
        g.add((b, OWL.hasValue, EDU[r]))
        rs.append(b)
    Collection(g, lst, rs)
    g.add((u, OWL.unionOf, lst))
    return u


def site_types(pres: str) -> tuple[dict, dict]:
    m, p = pres.split("_")
    v = pd.read_csv(f"{DATA}/vle.csv")
    v = v[(v.code_module == m) & (v.code_presentation == p)]
    types = {f"site_{i}": str(t).strip().lower() for i, t in zip(v.id_site, v.activity_type)}
    week = {f"site_{i}": int(w) for i, w in zip(v.id_site, v.week_from) if pd.notna(w)}
    return types, week


def build_kg(pres: str, df: pd.DataFrame) -> tuple[Graph, dict]:
    """Full knowledge graph (TBox + ABox) for one presentation. df = load_oulad() output."""
    t0 = time.time()
    m, p = pres.split("_")
    g = tbox()
    P, M = EDU[f"pres_{pres}"], EDU[f"module_{m}"]
    g.add((M, RDF.type, EDU.Module))
    g.add((P, RDF.type, EDU.Presentation))
    g.add((P, EDU.ofModule, M))
    c = pd.read_csv(f"{DATA}/courses.csv")
    ln = c[(c.code_module == m) & (c.code_presentation == p)].module_presentation_length.iloc[0]
    g.add((P, EDU.lengthDays, Literal(int(ln))))
    v = pd.read_csv(f"{DATA}/vle.csv")
    v = v[(v.code_module == m) & (v.code_presentation == p)]
    for r in v.itertuples():
        s = EDU[f"site_{r.id_site}"]
        g.add((s, RDF.type, EDU[class_name(str(r.activity_type).strip().lower())]))
        g.add((s, EDU.offeredIn, P))
        if pd.notna(r.week_from):
            g.add((s, EDU.weekFrom, Literal(int(r.week_from))))
            g.add((s, EDU.weekTo, Literal(int(r.week_to))))
    info = pd.read_csv(f"{DATA}/studentInfo.csv")
    info = info[(info.code_module == m) & (info.code_presentation == p)]
    for r in info.itertuples():
        st = EDU[f"student_{r.id_student}_{pres}"]
        g.add((st, RDF.type, EDU.Student))
        g.add((st, EDU.enrolledIn, P))
        g.add((st, EDU.hasFinalResult, EDU[r.final_result]))
    a = pd.read_csv(f"{DATA}/assessments.csv")
    a = a[(a.code_module == m) & (a.code_presentation == p)]
    for r in a.itertuples():
        x = EDU[f"assessment_{r.id_assessment}"]
        g.add((x, RDF.type, EDU[r.assessment_type]))
        g.add((x, EDU.assessmentOf, P))
        if pd.notna(r.date):
            g.add((x, EDU.dueDay, Literal(int(r.date))))
        g.add((x, EDU.weight, Literal(float(r.weight))))
    sa = pd.read_csv(f"{DATA}/studentAssessment.csv")
    sa = sa[sa.id_assessment.isin(a.id_assessment)]
    for r in sa.itertuples():
        st = EDU[f"student_{r.id_student}_{pres}"]
        sub = EDU[f"sub_{r.id_assessment}_{r.id_student}"]
        g.add((sub, RDF.type, EDU.AssessmentSubmission))
        g.add((st, EDU.hasSubmission, sub))
        g.add((sub, EDU.submittedFor, EDU[f"assessment_{r.id_assessment}"]))
        if pd.notna(r.score):
            g.add((sub, EDU.score, Literal(float(r.score))))
    for r in df.itertuples():
        st = EDU[f"student_{r.id_student}_{pres}"]
        s = EDU[r.site]
        it = EDU[f"int_{r.id_student}_{r.id_site}"]
        g.add((st, EDU.usedResource, s))
        g.add((st, EDU.hasInteraction, it))
        g.add((it, RDF.type, EDU.Interaction))
        g.add((it, EDU.onResource, s))
        g.add((it, EDU.firstDay, Literal(int(r.first_day))))
        g.add((it, EDU.totalClicks, Literal(int(r.clicks))))
    secs = time.time() - t0
    cnt = Counter(o for _, _, o in g.triples((None, RDF.type, None)))
    stats = {"presentation": pres, "triples": len(g), "build_seconds": round(secs, 2)}
    for k in ["Student", "Presentation", "Module", "Interaction", "AssessmentSubmission"]:
        stats[f"n_{k}"] = cnt.get(EDU[k], 0)
    stats["n_Assessment"] = sum(cnt.get(EDU[k], 0) for k in ["TMA", "CMA", "Exam"])
    sup_n = Counter()
    for t, s in SUPERCLASS.items():
        n = cnt.get(EDU[class_name(t)], 0)
        stats[f"n_{class_name(t)}"] = n
        sup_n[s] += n
    for s, n in sup_n.items():
        stats[f"n_{s}"] = n
    stats["n_LearningResource"] = sum(sup_n.values())
    return g, stats
