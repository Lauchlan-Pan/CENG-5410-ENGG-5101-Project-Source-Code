# Improving Predictive Expert Preloading for Resource-Constrained Collaborative MoE Inference

CENG 5410 Advanced Computer Architecture — Final Project Source Code Submission

This package contains core implementation excerpts corresponding to the course report. The shadow model preserves its execution Top-8 route and appends the highest-scoring unselected experts for speculative preloading. The main model independently selects and executes eight routed experts; surplus candidates do not add expert computations.

## Files

| File | Contents and original source |
| --- | --- |
| `shadow_candidates.py` | `widen_preload_candidates` from `src/prediction_semantics.py`, and the shadow branch of `MoeCallbackManager.predict_experts` from `src/preload_manager.py`. |
| `expert_placement.py` | Placement helpers from `src/expert_placement.py`; prediction-plan preparation and `correct_shadow_pred` from `src/MainWorker.py`. Correct predictions retain their workers, misses replace unused predictions, and remaining workers stay idle. |
| `expert_preloading.py` | Selected `ExpertWorker` methods from `src/ExpertWorker.py`: worker assignment, next-layer preload queue processing, asynchronous CPU-to-GPU weight copying, and on-demand loading for misses. |
| `evaluation.py` | `prediction_accuracy_summary` and `lightweight_performance` from `src/MainWorker.py`: route recall, containment, timing, and decode throughput. |
| `test_candidate_widening.py` | Six existing checks selected from `tests/test_prediction_accuracy.py` and `tests/test_prediction_placement.py`, with imports redirected to these excerpts. |
| `candidate_widths.json` | Routing configuration fragments for G = 8, 9, 10, based on the existing G=10 experiment configuration and width sweep in `scripts/run_gk_qualification.py`. |

Original method bodies are retained except for removal of unrelated scheduling, alternative predictors, warmup probes, and state-age diagnostics. Imports and class containers are shortened; prediction-plan preparation is grouped with `MainWorker` for presentation and its transport-operation guard is omitted. Model construction, communication, callback registration, and the full launcher are outside this excerpt package.

## Candidate widening configurations

| Candidate width G | Main execution k | Active expert workers | Surplus candidates |
| --- | --- | --- | --- |
| 8 | 8 | 8 | 0 |
| 9 | 8 | 9 | 1 |
| 10 | 8 | 10 | 2 |

Use `prediction_method = "shadow"`, `preload_candidate_count = G`, and `preload_placement = "ranked"`. Each worker has one dynamic expert slot. The JSON entries are configuration fragments, not deployment configurations; select one entry and supply the matching worker count in the original runtime. Keep the model, workload, precision, and other runtime settings fixed across widths. In the original launcher, candidate width is selected with `--preload_candidate_count 8`, `9`, or `10`.

## Evaluation metrics

For each matched decode token/layer decision i, let S_i be the main model's eight selected experts and P_i the shadow candidate set.

- **Route-prediction recall:** sum of |S_i ∩ P_i| divided by sum of |S_i|.
- **Top-8 containment:** fraction of decisions where S_i is a subset of P_i (`candidate_containment_rate`). This differs from exact-set equality when G > 8.
- **Decode throughput:** decode steps divided by decode elapsed time in seconds, excluding prefill (`tokens_per_second`).

Missing predictions contribute zero hits and failed containment. Route quality is scored using the final eligible route for the same token/layer; arrival timing and the placement snapshot are recorded separately. The always-active shared expert is excluded from routed-expert metrics.

## Dependencies and scope

Python 3.10+ and PyTorch are required for the selected CPU checks:

```bash
cd course_project_submission
python -m unittest test_candidate_widening.py
```

Full inference additionally requires CUDA, Hugging Face Transformers, vLLM with the original routing hooks, model weights, and the original project's communication, logging, tracing, expert-cache, and runtime initialization code. Worker loading methods retain calls to those runtime services; scoring expects the original route-ingestion method and histories. These excerpts are intended for source review and are not a standalone inference framework. Weights, datasets, experiment logs, and machine-specific deployment settings are not included.
