"""Deterministic expert-to-worker placement shared by dispatch paths."""

from __future__ import annotations

from collections.abc import Iterable


def _ordered_unique(expert_indices: Iterable[int]) -> list[int]:
    """Return first occurrences without changing router rank order."""
    result: list[int] = []
    seen: set[int] = set()
    for value in expert_indices:
        expert_idx = int(value)
        if expert_idx in seen:
            continue
        seen.add(expert_idx)
        result.append(expert_idx)
    return result


def load_by_index_placement(
    expert_indices: Iterable[int],
    worker_count: int,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Assign sorted unique experts to workers by their list position.

    Multicast workers use this placement when no shadow prediction is
    available.  Returning both directions lets TCP recovery target the worker
    that handled the original multicast request and therefore reuse its cached
    result.
    """
    if worker_count <= 0:
        raise ValueError(f"worker_count must be positive, got {worker_count}")

    worker_to_experts = {worker_idx: [] for worker_idx in range(worker_count)}
    expert_to_worker: dict[int, int] = {}
    for position, expert_idx in enumerate(
        sorted({int(value) for value in expert_indices})
    ):
        worker_idx = position % worker_count
        worker_to_experts[worker_idx].append(expert_idx)
        expert_to_worker[expert_idx] = worker_idx
    return worker_to_experts, expert_to_worker


def load_by_rank_placement(
    expert_indices: Iterable[int],
    worker_count: int,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Assign candidates by router rank, preserving first occurrence order.

    The isolated G>k topology uses this placement so workers 0..k-1 retain the
    shadow's authoritative top-k prefix while workers k..G-1 hold surplus
    preload-only candidates.  The legacy sorted placement remains available
    through :func:`load_by_index_placement`.
    """
    if worker_count <= 0:
        raise ValueError(f"worker_count must be positive, got {worker_count}")

    worker_to_experts = {worker_idx: [] for worker_idx in range(worker_count)}
    expert_to_worker: dict[int, int] = {}
    for position, expert_idx in enumerate(_ordered_unique(expert_indices)):
        worker_idx = position % worker_count
        worker_to_experts[worker_idx].append(expert_idx)
        expert_to_worker[expert_idx] = worker_idx
    return worker_to_experts, expert_to_worker


import logging
import time
from typing import Any, Dict, Optional, Tuple
import torch

logger = logging.getLogger(__name__)


class MainWorker:
    """Placement excerpts from src/MainWorker.py; runtime construction is omitted."""

    def _prepare_shadow_prediction_message(
        self,
        message: Dict[str, Any],
    ) -> None:
        """Prepare immutable worker-placement data in the receive thread."""
        selected = message.get("selected_experts")
        if not isinstance(selected, torch.Tensor):
            return
        flattened = [int(x) for x in selected.reshape(-1).tolist()]
        if str(message.get("preload_placement", "sorted")).lower() == "ranked":
            pred_unique = tuple(dict.fromkeys(flattened))
        else:
            pred_unique = tuple(sorted(set(flattened)))
        message["_prediction_plan"] = {
            "pred_unique": pred_unique,
            "pred_worker_by_expert": {
                expert_idx: worker_idx
                for worker_idx, expert_idx in enumerate(pred_unique)
            },
        }

    def correct_shadow_pred(
        self,
        shadow_preds: torch.Tensor,
        activated_experts: torch.Tensor,
        prediction_plan: Optional[Dict[str, Any]] = None,
    ) -> tuple[dict[str, list[Tuple[int, str]]], dict[int, int]]:
        """
        Compares shadow-predicted experts against actually selected experts.

        Args:
            shadow_preds (`torch.Tensor`): Shadow node predicted expert indices. 
            selected_experts (`torch.Tensor`): Main node actually selected experts.
                Shape: `[batch_size, num_experts_per_tok]`.

        Returns:
            worker2expert (`Dict[int, Tuple[int, str]]`): A dictionary mapping 
                `worker_idx` to the experts that needs to be loaded and 
                the status of the prediction, where `status` is one of::
            - "correct": The shadow-predicted expert matches the activated expert.
            - "missed": A missed expert is assigned to run on the corresponding worker.
            - "idle": No expert to run for this prediction slot.

            expert2worker (`Dict[int, int]`): A mapping from `expert_idx` to 
                `worker_idx` (the worker responsible for running that expert).

        Notes:
            - When shadow predictions cover fewer experts than activated experts,
                only the available predictions will be used, some workers will not
                preloaded experts.
            - The key of worker2expert uses string type to avoid msgpack 
                serialization error.
        """

        started_ns = time.perf_counter_ns()
        # Optional device scheduling branch omitted.
        # worker2expert: worker_idx -> [ (expert_idx, status), ... ]
        worker2expert: dict[str, list[Tuple[int, str]]] = {
            str(w_idx): [] for w_idx in range(len(self.comm.expert_worker_ranks))
        }
        # expert2worker: expert_idx -> worker_rank
        expert2worker: dict[int, int] = {}
        # These are eight-element CPU tensors in decode.  Python set
        # construction is substantially cheaper here than launching two
        # generic torch.unique kernels and preserves the same sorted mapping.
        prepared_unique = (
            prediction_plan.get("pred_unique")
            if isinstance(prediction_plan, dict) else None
        )
        pred_unique: list[int] = (
            [int(value) for value in prepared_unique]
            if isinstance(prepared_unique, (tuple, list))
            else sorted(
                {int(value) for value in shadow_preds.reshape(-1).tolist()}
            )
        )
        prepared_workers = (
            prediction_plan.get("pred_worker_by_expert")
            if isinstance(prediction_plan, dict) else None
        )
        pred_worker_by_expert = (
            {int(expert): int(worker) for expert, worker in prepared_workers.items()}
            if isinstance(prepared_workers, dict)
            else {expert: worker for worker, expert in enumerate(pred_unique)}
        )
        if len(pred_unique) > len(self.comm.expert_worker_ranks):
            raise RuntimeError(
                "Shadow prediction has more unique candidates than workers: "
                f"{len(pred_unique)} > {len(self.comm.expert_worker_ranks)}"
            )
        activated_unique: list[int] = sorted(
            {int(value) for value in activated_experts.reshape(-1).tolist()}
        )

        pred_set, activated_set = set(pred_unique), set(activated_unique)
        missed_experts = activated_set - pred_set
        correct_preds = activated_set & pred_set
        mispredicts = pred_set - correct_preds

        if len(mispredicts) < len(missed_experts):
            logger.warning(
                "Expected more mispredicts than misses to load missed experts, "
                f"got {len(mispredicts)} < {len(missed_experts)}. Some workers "
                f"will not have preloaded experts."
            )

        # Keep replacement deterministic across runs.  Workers preload the
        # sorted prediction at the same indices, so every matching expert must
        # remain on its preloaded worker while misses replace false predictions.
        iter_missed_experts = iter(sorted(missed_experts))
        # handle correct predictions and missed predictions
        for pred_expert in pred_unique:
            pred_idx = pred_worker_by_expert[pred_expert]
            if pred_expert in correct_preds:
                worker2expert[str(pred_idx)].append((pred_expert, "correct"))
                expert2worker[pred_expert] = pred_idx
            else: # mispredict
                try:
                    missed_expert = next(iter_missed_experts)
                    worker2expert[str(pred_idx)].append((missed_expert, "missed"))
                    expert2worker[missed_expert] = pred_idx
                except StopIteration:
                    if str(pred_idx) not in worker2expert:
                        worker2expert[str(pred_idx)] = []
                    worker2expert[str(pred_idx)].append((-1, "idle"))

        # check if all missed experts are assigned worker for calculation
        try:
            next(iter_missed_experts)
            raise RuntimeError("Some missed experts are not assigned worker")
        except StopIteration:
            pass
        for assignments in worker2expert.values():
            if not assignments:
                assignments.append((-1, "idle"))

        rt_data = getattr(self, "rt_data", None)
        if rt_data is not None:
            rt_data.add_phase_time(
                "prediction_placement", time.perf_counter_ns() - started_ns
            )
        return worker2expert, expert2worker
