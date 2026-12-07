# Ontology, knowledge graph and semantic recommender (Sections 4.2, 4.3, 5, 6 and 8.1)

## Files

| File | Content |
|---|---|
| `ontology.py` | TBox (rdflib), mapping of the activity types to the super-classes, knowledge graph builder |
| `build_kg.py`, `kg_stats.csv`, `ontology/` | Ontology for release (`oulad_edu_tbox.ttl` and `.owl`), `activity_type_mapping.csv`, knowledge graph of AAA_2013J (`kg_AAA_2013J.ttl`) and its statistics |
| `semrec.py` | Semantic recommender: rule mining, generalized rules, ontology-guided pruning, ranking, closed-world handling and explanations |
| `run_eval.py` | Pre-specified setting (lift 1.2) and its ablations on the 22 presentations, cutoffs 30/60/90, K 5/10 |
| `run_tuned.py` | Selection of the setting on a validation set drawn from the training students, then a single run on the test students |
| `summary*.csv`, `rule_stats.csv`, `main_table_c60_k10.md` | Results of the pre-specified (`summary.csv`) and selected (`summary_tuned.csv`) settings |
| `validation*.csv`, `validation*_decision.json` | Validation results and decisions (week preference, choice of the setting) |
| `explanations_example.csv` | Example recommendations with their explanations (EEE_2014J) |
| `reasoning.py`, `reasoning_table.md` | First implementation of the four rule languages (the controlled benchmark of the article is in `exp_bench/`) |
| `snippets/` | Code of supplementary section S2 in OWL (Manchester syntax), SWRL, SHACL-AF and SPARQL |
| `pellet_java21/` | To be created: Pellet 2.3.1 jar files from owlready2 0.47 (see the main README) |

## Ontology and knowledge graph

Namespace `https://w3id.org/oulad-edu#`. Main classes: Student (with SuccessfulStudent ≡ Student ⊓ (hasFinalResult value Pass ⊔
hasFinalResult value Distinction)), Module, Presentation, Assessment (TMA, CMA, Exam), AssessmentSubmission, Interaction,
FinalResult, Recommendation, and LearningResource with three levels (super-class, activity type, learning resource). The four
super-classes are declared disjoint. The confidence, lift and support of the rules are OWL annotation properties.

| Super-class | Activity types |
|---|---|
| ContentResource | oucontent, resource, page, subpage, url, glossary, dataplus, folder, dualpane, htmlactivity |
| InteractiveActivity | quiz, externalquiz, questionnaire, repeatactivity |
| CommunicationActivity | forumng, oucollaborate, ouwiki, ouelluminate, sharedsubpage |
| NavigationResource | homepage |

The class of the activity type `resource` is named `ResourceActivity` to avoid a clash with `rdfs:Resource`. The knowledge
graph of AAA_2013J has 153,022 triples (383 students, 211 learning resources, 24,112 interactions, 6 assessments, 1,633
submissions) and is built in 4.3 seconds. Its consistency with the ontology was checked with Pellet.

## Recommender (`semrec.py`)

1. Specific rules between learning resources (two items), mined from the training students by exact pair counting.
2. Generalized rules: each transaction is extended with the activity type and the super-class of its learning resources;
   rules between an item and one of its ancestors are excluded.
3. Pruning: a rule is removed when a more general rule with the same consequent (empty antecedent, or antecedent replaced by
   its activity type or super-class) has at least the same confidence.
4. Ranking: rules with a learning resource as consequent (specific or with a generalized antecedent) are ordered by
   confidence and then lift; rules with a class consequent are used only when fewer than K candidates exist, and their
   candidates are ordered by confidence, lift and popularity. Remaining ties are broken by the identifier of the resource.
5. Closed world: learning resources already used by the student are never recommended.
6. Explanations: built from the rule and the hierarchy path of the recommended learning resource.

## Settings

- Pre-specified setting: rules of successful students, support 0.05, confidence 0.7, lift 1.2 (`run_eval.py`).
- Selected setting: six candidate settings were fixed in advance and compared on validation students (20% of the training
  students, cutoff 60, NDCG@10); the selected one mines the rules of successful students without a lift threshold
  (`run_tuned.py`, `summary_tuned.csv`). The week preference had no effect on validation and is switched off.

## Notes

- The splits are those of `exp_baselines` (`build_split`, seed 42), and the script checks that the test students are the
  same for every training population.
- The rules are mined with an exact co-occurrence implementation instead of mlxtend FP-Growth; the rules are identical for
  itemsets of two items and the computation is faster.
- `reasoning.py` is a first comparison of the rule languages, run under variable machine load; the results reported in the
  article come from the controlled benchmark in `exp_bench/`, and the verification of all rule kinds is in `exp_robustness/`.
