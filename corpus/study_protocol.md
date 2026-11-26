# Study protocol (draft) — illumination model and lighting-design behaviour in VR

## Research question
How do different lighting simulation methods affect the way novices design and evaluate exhibition lighting in VR?

## Hypotheses
- **H1** – Participants reproduce a reference lighting more accurately (higher match score) with richer illumination models (indirect > shadows > direct).
- **H2** – Richer models reduce trial-and-error: fewer adjustments to reach the final design.
- **H3** – Richer models increase perceived realism and confidence in the result, at no extra workload (NASA-TLX).

## Design
- Within-subjects, one factor: **illumination model** (Direct / Direct + shadows / Direct + indirect).
- Order counterbalanced with a 3 × 3 Latin square; target N = 18 (6 per order).
- Each condition: one *match reference* trial (different but equivalent reference scenes per condition to avoid memorisation) and one 5-minute *free design* trial.

## Participants
Adults with no professional lighting-design training, normal or corrected vision, no history of cybersickness. Recruitment on campus; informed consent; right to stop at any time.

## Procedure (≈ 50 min)
1. Consent, demographics, VR experience (5 min)
2. Tutorial in a neutral room: select, move, aim, adjust intensity / colour temperature / beam (8 min)
3. Three blocks, one per model: match trial → free design → short questionnaire (3 × 10 min)
4. Final ranking of the three models and semi-structured interview (7 min)

## Measures
| Type | Measure | Source |
|---|---|---|
| Performance | Match score (illuminance similarity on all exhibits) | app log, `finish` event |
| Performance | Completion time | app log |
| Behaviour | Number of adjustments, parameters changed, order of actions | app log, `adjust` events |
| Outcome | Conservation compliance (exhibits within target lux range) | app log, final configuration |
| Subjective | NASA-TLX (raw), perceived realism (7-point), confidence (7-point) | questionnaire |
| Comfort | Simulator Sickness Questionnaire before/after | questionnaire |
| Qualitative | Strategies, difficulties, preferred model | interview, thematic analysis |

## Analysis
Friedman tests across the three models with Kendall's W; Holm-corrected Wilcoxon signed-rank post-hoc tests with r effect sizes (`analyze.py`). Order effects checked by adding order as a between factor in an aligned-rank-transform ANOVA (ARTool) if the pilot suggests learning effects.

## Pilot
Run the full protocol with 3–6 people to calibrate task difficulty, check that logging captures every action and estimate effect sizes for a power analysis.
