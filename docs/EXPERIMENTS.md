# GlycoTwin research registry

Each number identifies a research question. Follow-ups share the parent ID. Feasibility checks can close a question before a model runs. These entries describe offline research. The [application boundary](../README.md#project-boundary-deployed-fyp-app-vs-offline-research-lab) identifies app features separately.

The public release provides [selected aggregates](../data/verified_results.json) and a [synthetic reproduction of evaluation methods](../README.md). Raw inputs, trained weights and private lab runs are excluded. A tie means the comparison did not establish a difference.

| ID | Data or method | Outcome or constraint |
| --- | --- | --- |
| EXP-001 | Meal model comparison on Shanghai, CGMacros and Ohio | Personalized trees led on peak rise in the two main cohorts. |
| EXP-002 | Nested participant holdout for prediction intervals | Coverage met tolerance in 16 cells. Width poorly ranked difficult meals. |
| EXP-003 | Forecast horizons from 30 to 120 minutes | Error increased with horizon. |
| EXP-004 | CLIP dish shortlist on local and SMF photos | Trained head improved top-five accuracy on covered classes. |
| EXP-005 | Propagated carbohydrate measurement noise | Input error affected forecast quality. |
| EXP-006 | Multilingual retrieval | Established a graded question set and measured hybrid recall. |
| EXP-007 | Coach safety checks | Tested 64 initial scenarios with later multilingual extensions. |
| EXP-008 | Sensor gaps and timestamp perturbations | Identified degradation under block gaps. |
| EXP-009 | Participant summary features | Improved peak-rise MAE on Shanghai and CGMacros. |
| EXP-010 | Chronos-Bolt fine-tuning | Improved over zero-shot on CGMacros but lacked meal covariates. |
| EXP-011 | Post-meal scoring protocol | Peak-rise and exposure errors differentiated models. |
| EXP-012 | Health-context features | Limited data availability constrained the comparison. |
| EXP-013 | Personalization history length | Insufficient records for a 14-day comparison on both main cohorts. |
| EXP-014 | Residual drift monitoring | Partial support for a rolling error trigger. |
| EXP-015 | Adaptive conformal intervals | Met coverage criteria in the tested settings. |
| EXP-016 | Monocular portion estimation | No candidate passed initial screening. |
| EXP-017 | Nutrition5k elicitation simulation | Four questions minimized error in the noisy comparison. |
| EXP-018 | Exposure uncertainty | Difficulty ranking helped, interval efficiency hypothesis failed. |
| EXP-019 | Ambient Chronos-Bolt forecasts | No replacement for the existing baseline. |
| EXP-020 | Chronos-2 with future carbs | Covariates improved all eight comparisons. Tied trees on CGMacros peak rise. |
| EXP-021 | GlycoCare+ recognition | Did not meet the tested criteria. |
| EXP-022 | SMF classification comparison | Trained head reached 93.8% top-five on 1,466 held-out images. |
| EXP-023 | DiaTrend long histories | Mixed outcomes with sparse long-term follow-up. |
| EXP-024 | DunbaaBERT retrieval | Urdu recall below the hybrid baseline. |
| EXP-025 | Walk coefficient and constants audit | Proposed effect bound remained unresolved. |
| EXP-026 | Cold-start phenotype defaults | Identified candidate replacements for baseline parameters. |
| EXP-027 | Volume height factor | Could not identify a pooled replacement. |
| EXP-028 | Dish density estimates | Identified a candidate density revision for daal mash. |
| EXP-029 | Chronos-3 zero-shot | Did not meet the comparison criterion. |
| EXP-030 | Urdu chunking | No supported retrieval improvement. |
| EXP-031 | Additional time-series candidates | No candidate advanced. Licensing constrained one option. |
| EXP-032 | T1D-UOM sleep features | No clear difference. |
| EXP-033 | Timestral | Zero-shot criterion failed. Fine-tuning exceeded available compute. |
| EXP-034 | OpenCGM frozen features | No clear gain on either cohort. |
| EXP-035 | CGMacros meal-image features | No clear gain from feature fusion. |
| EXP-036 | DOCAS alignment | Stopped at feasibility review before model execution. |
| EXP-037 | GlucoChinook masked inputs | Required data missing. No inference run. |
| EXP-038 | Insulin-aware trees and DOCAS | Stopped at data eligibility check. |
| EXP-039 | GlucoPRISM embeddings | No clear gain on either cohort. |
| EXP-040 | Reranking 180 multilingual queries | Top-20 recall improved by 5.8 points at an estimated 19 seconds per query on CPU. |
| EXP-041 | Meal-image residual fusion | Performed worse in the tested configuration. |
| EXP-042 | Chronos-Bolt extension | Training package prepared. No model run. |
| EXP-043 | Roman Urdu reader benchmark | Completed the reader subsample only. |
| EXP-044 | TabPFN-TS | Did not meet the target on CGMacros. |
| EXP-045 | Tafsut adapter | Small covariate effect did not establish an overall win. |
| EXP-046 | AI-READI personalization | Lower ambient MAE across nine cohort and horizon combinations. |
| EXP-047 | AI-READI horizon and coverage audit | Horizon rule failed its preset criterion. Six coverage cells exceeded tolerance. |
