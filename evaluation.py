"""Route-quality and decode-timing excerpts from src/MainWorker.py."""
from __future__ import annotations
from typing import Any, Dict, List, Tuple
from src.distributed_trace import trace_instant


class MainWorkerCommunication:
    """Scoring method; route ingestion and runtime construction are omitted."""

    def prediction_accuracy_summary(
        self, *, include_rows: bool = True
    ) -> Tuple[Dict[str, Any], list[Dict[str, Any]]]:
        """Compare every main route with the matching shadow token/layer route."""
        self._ingest_shadow_preds()
        rows: list[Dict[str, Any]] = []
        count = 0
        total_actual = total_pred = total_intersection = 0
        available_actual = available_intersection = 0
        total_positions = matching_positions = 0
        available_positions = 0
        exact = contained = available = in_time = 0

        def new_counter() -> dict[str, int]:
            return {
                "token_layers": 0,
                "actual_experts": 0,
                "predicted_experts": 0,
                "intersection_experts": 0,
                "available_actual_experts": 0,
                "available_intersection_experts": 0,
                "available": 0,
                "in_time": 0,
                "exact": 0,
                "contained": 0,
            }

        def update_counter(
            counter: dict[str, int],
            *,
            actual_count: int,
            predicted_count: int,
            intersection_count: int,
            is_available: bool,
            arrived_in_time: bool,
            is_exact: bool,
            is_contained: bool,
        ) -> None:
            counter["token_layers"] += 1
            counter["actual_experts"] += actual_count
            counter["predicted_experts"] += predicted_count
            counter["intersection_experts"] += intersection_count
            counter["available"] += int(is_available)
            counter["in_time"] += int(arrived_in_time)
            counter["exact"] += int(is_exact)
            counter["contained"] += int(is_contained)
            if is_available:
                counter["available_actual_experts"] += actual_count
                counter["available_intersection_experts"] += intersection_count

        def render_counter(counter: dict[str, int]) -> dict[str, int | float]:
            token_layers = counter["token_layers"]
            actual_experts = counter["actual_experts"]
            available_actual_experts = counter["available_actual_experts"]
            available_count = counter["available"]
            return {
                **counter,
                "expert_recall": (
                    counter["intersection_experts"] / actual_experts
                    if actual_experts else 0.0
                ),
                "available_expert_recall": (
                    counter["available_intersection_experts"]
                    / available_actual_experts
                    if available_actual_experts else 0.0
                ),
                "prediction_coverage": (
                    available_count / token_layers if token_layers else 0.0
                ),
                "in_time_rate": (
                    counter["in_time"] / token_layers if token_layers else 0.0
                ),
                "exact_set_rate": (
                    counter["exact"] / token_layers if token_layers else 0.0
                ),
                "candidate_containment_rate": (
                    counter["contained"] / token_layers
                    if token_layers else 0.0
                ),
            }

        per_layer: dict[int, dict[str, int]] = {}
        per_decode_position: dict[int, dict[str, int]] = {}
        for key in sorted(self.shadow_actual_history):
            count += 1
            layer_idx = int(key[1])
            decode_position = max(0, int(key[0]) - 1)
            layer_counts = per_layer.setdefault(layer_idx, new_counter())
            position_counts = per_decode_position.setdefault(
                decode_position, new_counter()
            )
            actual_tensor = self.shadow_actual_history[key]
            actual_flat = [int(x) for x in actual_tensor.reshape(-1).tolist()]
            actual_set = set(actual_flat)
            # _ingest_shadow_preds() has drained all terminal route events at
            # entry.  Its mutable map contains the final eligible event:
            # matched speculative prefixes remain, tombstoned mismatch
            # prefixes are removed, and replay/continuation events replace
            # them.  This deliberately permits a valid late route while the
            # separately retained placement snapshot records what production
            # could use in time.
            message = self.shadow_pred_history.get(key)
            placement_message = getattr(
                self, "shadow_scored_history", {}
            ).get(key)
            pred_flat: List[int] = []
            recv_us = None
            if message is not None:
                available += 1
                pred_tensor = message["selected_experts"]
                pred_flat = [int(x) for x in pred_tensor.reshape(-1).tolist()]
                recv_us = message.get("_transport_recv_us")
            pred_set = set(pred_flat)
            intersection = actual_set & pred_set
            deadline_us = self.shadow_pred_deadlines_us[key]
            arrived_in_time = isinstance(recv_us, int) and recv_us <= deadline_us
            in_time += int(arrived_in_time)
            is_exact = bool(pred_flat) and pred_set == actual_set
            is_contained = bool(pred_flat) and actual_set <= pred_set
            exact += int(is_exact)
            contained += int(is_contained)
            total_actual += len(actual_set)
            total_pred += len(pred_set)
            total_intersection += len(intersection)
            if message is not None:
                available_actual += len(actual_set)
                available_intersection += len(intersection)
            position_count = min(len(actual_flat), len(pred_flat))
            total_positions += len(actual_flat)
            if message is not None:
                available_positions += len(actual_flat)
            matching_positions += sum(
                actual_flat[i] == pred_flat[i] for i in range(position_count)
            )
            counter_args = {
                "actual_count": len(actual_set),
                "predicted_count": len(pred_set),
                "intersection_count": len(intersection),
                "is_available": message is not None,
                "arrived_in_time": arrived_in_time,
                "is_exact": is_exact,
                "is_contained": is_contained,
            }
            update_counter(layer_counts, **counter_args)
            update_counter(position_counts, **counter_args)
            if include_rows:
                rows.append({
                    "target_main_token_idx": key[0],
                    "decode_position": decode_position,
                    "shadow_token_idx": (
                        message.get("shadow_token_idx") if message else None
                    ),
                    "layer_idx": key[1],
                    "available": message is not None,
                    "primary_missing_is_miss": message is None,
                    "in_time": arrived_in_time,
                    "lead_ms": (
                        (deadline_us - recv_us) / 1000.0
                        if isinstance(recv_us, int) else None
                    ),
                    "actual": actual_flat,
                    "predicted": pred_flat,
                    "intersection": sorted(intersection),
                    "recall": (
                        len(intersection) / len(actual_set)
                        if actual_set else 1.0
                    ),
                    "precision": (
                        len(intersection) / len(pred_set)
                        if pred_set else 0.0
                    ),
                    "exact_set": is_exact,
                    "contained": is_contained,
                    "route_event_id": (
                        message.get("route_event_id") if message else None
                    ),
                    "route_generation_id": (
                        message.get("route_generation_id") if message else None
                    ),
                    "route_generation_phase": (
                        message.get("route_generation_phase") if message else None
                    ),
                    "prediction_provenance": (
                        message.get("prediction_provenance") if message else None
                    ),
                    "prediction_received_us": recv_us,
                    "production_selection_us": deadline_us,
                    "placement_available": placement_message is not None,
                    "placement_route_event_id": (
                        placement_message.get("route_event_id")
                        if placement_message else None
                    ),
                    "placement_route_generation_id": (
                        placement_message.get("route_generation_id")
                        if placement_message else None
                    ),
                    "placement_route_generation_phase": (
                        placement_message.get("route_generation_phase")
                        if placement_message else None
                    ),
                    "placement_prediction_provenance": (
                        placement_message.get("prediction_provenance")
                        if placement_message else None
                    ),
                    "placement_received_us": (
                        placement_message.get("_transport_recv_us")
                        if placement_message else None
                    ),
                })
        summary = {
            "token_layers": count,
            "expert_prediction_hit_rate": (
                total_intersection / total_actual if total_actual else 0.0
            ),
            "prediction_coverage": available / count if count else 0.0,
            "in_time_rate": in_time / count if count else 0.0,
            "available_in_time_rate": (
                in_time / available if available else 0.0
            ),
            "per_layer": {
                str(layer_idx): render_counter(layer_counts)
                for layer_idx, layer_counts in sorted(per_layer.items())
            },
            "per_decode_position": {
                str(position): render_counter(position_counts)
                for position, position_counts in sorted(
                    per_decode_position.items()
                )
            },
            "expert_recall": total_intersection / total_actual if total_actual else 0.0,
            "available_expert_recall": (
                available_intersection / available_actual if available_actual else 0.0
            ),
            "expert_precision": total_intersection / total_pred if total_pred else 0.0,
            "exact_set_rate": exact / count if count else 0.0,
            "available_exact_set_rate": exact / available if available else 0.0,
            "candidate_containment_rate": contained / count if count else 0.0,
            "available_candidate_containment_rate": (
                contained / available if available else 0.0
            ),
            "position_accuracy": (
                matching_positions / total_positions if total_positions else 0.0
            ),
            "available_position_accuracy": (
                matching_positions / available_positions
                if available_positions else 0.0
            ),
        }
        trace_instant(
            "shadow prediction accuracy summary",
            "shadow_prediction_accuracy",
            track="preload",
            args=summary,
        )
        return summary, rows


class MainWorkerRuntimeData:
    """Decode timing method; runtime timestamps are populated by the main node."""

    def lightweight_performance(self) -> dict[str, float | int]:
        decode_steps = max(0, self._model_step_idx)
        if (
            self.inference_started_at is None
            or self.inference_finished_at is None
        ):
            return {
                "total_ms": 0.0,
                "ttft_ms": 0.0,
                "decode_ms": 0.0,
                "decode_steps": decode_steps,
                "tpot_ms": 0.0,
                "tokens_per_second": 0.0,
            }
        prefill_finished = (
            self.prefill_finished_at
            if self.prefill_finished_at is not None
            else self.inference_finished_at
        )
        total_ms = (
            self.inference_finished_at - self.inference_started_at
        ) * 1000.0
        ttft_ms = (
            prefill_finished - self.inference_started_at
        ) * 1000.0
        decode_ms = (
            self.inference_finished_at - prefill_finished
        ) * 1000.0
        tpot_ms = decode_ms / decode_steps if decode_steps else 0.0
        return {
            "total_ms": total_ms,
            # This matches the established detailed-timing definition: the
            # synchronized prefill forward has completed and first-token
            # selection is about to begin.
            "ttft_ms": ttft_ms,
            "decode_ms": decode_ms,
            "decode_steps": decode_steps,
            "tpot_ms": tpot_ms,
            "tokens_per_second": 1000.0 / tpot_ms if tpot_ms else 0.0,
        }
