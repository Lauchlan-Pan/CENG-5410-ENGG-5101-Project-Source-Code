"""Candidate selection excerpts from src/prediction_semantics.py and src/preload_manager.py."""

from __future__ import annotations
from typing import Callable
import torch


def widen_preload_candidates(
    selected_experts: torch.Tensor,
    router_logits: torch.Tensor,
    candidate_count: int | None,
) -> torch.Tensor:
    """Extend the shadow route with ranked preload-only candidates.

    ``selected_experts`` is the route already chosen by vLLM and is never
    modified in place.  The returned tensor starts with that exact route and
    appends the highest-logit experts not already selected.  Keeping the
    authoritative shadow top-k as the prefix makes this safe even if a router
    applies selection details beyond a plain ``topk(router_logits)``.
    """
    if candidate_count is None:
        return selected_experts
    if selected_experts.ndim != 2 or router_logits.ndim != 2:
        raise ValueError(
            "selected_experts and router_logits must both be rank-2 tensors"
        )
    if selected_experts.shape[0] != router_logits.shape[0]:
        raise ValueError(
            "selected_experts and router_logits must have the same token count"
        )

    execution_top_k = int(selected_experts.shape[1])
    candidate_count = int(candidate_count)
    if candidate_count < execution_top_k:
        raise ValueError(
            "preload candidate count cannot be smaller than execution top-k: "
            f"{candidate_count} < {execution_top_k}"
        )
    if candidate_count > int(router_logits.shape[1]):
        raise ValueError(
            "preload candidate count exceeds the number of routed experts: "
            f"{candidate_count} > {router_logits.shape[1]}"
        )
    if candidate_count == execution_top_k:
        return selected_experts

    ranked_experts = torch.topk(
        router_logits, k=candidate_count, dim=-1, sorted=True
    ).indices
    widened_rows: list[list[int]] = []
    for selected_row, ranked_row in zip(
        selected_experts.detach().cpu().tolist(),
        ranked_experts.detach().cpu().tolist(),
    ):
        widened = [int(expert_idx) for expert_idx in selected_row]
        seen = set(widened)
        if len(seen) != len(widened):
            raise ValueError("shadow top-k route contains duplicate experts")
        for expert_idx in ranked_row:
            expert_idx = int(expert_idx)
            if expert_idx in seen:
                continue
            widened.append(expert_idx)
            seen.add(expert_idx)
            if len(widened) == candidate_count:
                break
        widened_rows.append(widened)

    return torch.tensor(
        widened_rows,
        dtype=selected_experts.dtype,
        device=selected_experts.device,
    )


class MoeCallbackManager:
    """Shadow prediction method; construction and transport are omitted."""

    def predict_experts(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        select_experts_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ):
        if self.config.prediction_method == "shadow":
            return layer_idx, widen_preload_candidates(
                topk_ids,
                router_logits,
                self.config.preload_candidate_count,
            )
