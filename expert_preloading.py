"""Expert loading excerpts from src/ExpertWorker.py; runtime construction is omitted."""
from __future__ import annotations
import logging
import queue
import random
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple
import torch
from expert_placement import load_by_index_placement, load_by_rank_placement
# These runtime helpers are supplied by the original project.
from src.distributed_trace import trace_instant, trace_span_datetimes
from src.LoggingConfig import no_logging

ExpertUid = Tuple[int, int]
logger = logging.getLogger(__name__)


class ExpertWorker:
    def _copy_cached_expert_to_device(
        self,
        expert: torch.nn.Module,
        expert_uid: ExpertUid,
    ) -> Tuple[torch.cuda.Event, torch.cuda.Event, datetime]:
        source = self.experts_cpu_cached[expert_uid].buffer  # type: ignore[attr-defined]
        if source.device.type != "cpu":
            raise ValueError(f"Cached expert {expert_uid} must reside on CPU")

        if not source.is_pinned():
            module_key = id(expert)
            staging = self._pinned_staging_by_module.get(module_key)
            if (
                staging is None
                or staging.numel() != source.numel()
                or staging.dtype != source.dtype
            ):
                staging = torch.empty(
                    source.shape,
                    dtype=expert.buffer.dtype,  # type: ignore[attr-defined]
                    device="cpu",
                    pin_memory=True,
                )
                self._pinned_staging_by_module[module_key] = staging
            staging.copy_(source)
            source = staging

        staging_ready_at = datetime.now()
        with torch.cuda.device(self.device):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(torch.cuda.current_stream(self.device))
            expert.buffer.copy_(source, non_blocking=True)  # type: ignore[attr-defined]
            end_event.record(torch.cuda.current_stream(self.device))
        return start_event, end_event, staging_ready_at

    def load_expert(
        self,
        expert_uid: ExpertUid,
        save_in_dict: Optional[Dict[ExpertUid, torch.nn.Module]] = None,
    ) -> Optional[ExpertUid]:
        request_start = datetime.now()
        # wait for any in-flight expert load to finish
        for expert_uid_in_loading in list(self.expert_load_events.keys()):
            self._synchronize_expert_load(expert_uid_in_loading)
        trace_start = datetime.now()
        load_queue_wait_ms = (trace_start - request_start).total_seconds() * 1000.0

        logger.verbose(f"Load {expert_uid} started")
        original_expert_uid = expert_uid
        unloaded_expert_uid = None

        if expert_uid in self.experts:
            expert = self.experts[expert_uid]
            # logger.warning(f"Expert {expert_uid} already loaded at {self.addr}, skipping")
        elif expert_uid in self.fixed_experts:
            if self.fixed_experts[expert_uid] == "to_be_cached":
                expert = self._load_expert(expert_uid)
            else:
                logger.warning(f"Fixed expert {expert_uid} already loaded at {self.addr}, skipping")
                expert = self.fixed_experts[expert_uid]
        else:
            assert expert_uid in self.experts_cpu_cached, f"Expert {expert_uid} not in pinned memory"
            unloaded_expert_uid, expert = next(iter(self.experts.items()))

            # Ensure any in-flight computation on the expert to be unloaded is completed
            if self.calculating is not None and self.calculating == unloaded_expert_uid:
                logger.error(f"Worker {self.addr} is calculating {unloaded_expert_uid}, skipping {expert_uid}")
                raise RuntimeError(f"Worker {self.addr} is calculating {unloaded_expert_uid}, skipping {expert_uid}")
            del self.experts[unloaded_expert_uid]

            logger.verbose(f"Swapping expert {unloaded_expert_uid} with {expert_uid}")
            start_event, end_event, staging_ready_at = self._copy_cached_expert_to_device(
                expert, expert_uid
            )
            self.expert_load_start_events[expert_uid] = start_event
            self.expert_load_events[expert_uid] = end_event
            self.expert_load_staging_ready_at[expert_uid] = staging_ready_at

            logger.verbose(f"Unloaded expert {unloaded_expert_uid} at {self.addr}")

        expert_uid = original_expert_uid

        if save_in_dict is not None:
            save_in_dict[expert_uid] = expert
        logger.verbose(f"Load {expert_uid} finished")
        trace_args = dict(self._trace_context)
        trace_args.update({
            "expert_uid": list(expert_uid),
            "unloaded_expert_uid": (
                list(unloaded_expert_uid)
                if unloaded_expert_uid is not None else None
            ),
            "save_in_fixed": save_in_dict is self.fixed_experts,
            "save_in_gpu_cache": save_in_dict is self.experts,
            "load_queue_wait_ms": load_queue_wait_ms,
        })
        if expert_uid in self.expert_load_events:
            # Close the span only after the CUDA event is synchronized.  This
            # preserves asynchronous preloading while measuring residency time,
            # rather than merely the CPU enqueue call.
            self.expert_load_trace_starts[expert_uid] = trace_start
            self.expert_load_trace_args[expert_uid] = trace_args
        else:
            trace_span_datetimes(
                f"load expert L{expert_uid[0]} E{expert_uid[1]}",
                "load_expert",
                trace_start,
                datetime.now(),
                track="load",
                args=trace_args,
            )
        return unloaded_expert_uid

    def handle_loading_requests(self, has_next_chunk: bool):
        assert isinstance(self.loading_queue, queue.PriorityQueue)
        if self.is_prefilling:
            if (
                not has_next_chunk
                and self.last_calc_layer + 1 >= self.model_config.num_hidden_layers
            ):
                # Main diagram token 0 is prefill.  Some prefill request paths
                # carry -1 because no output token existed when the request
                # was formed.  Normalize the completed phase here so the
                # already-queued token-1/L0 prediction becomes immediately
                # loadable before the first decode request arrives.
                self.last_calc_token_idx = max(0, self.last_calc_token_idx)
                self.is_prefilling = False
                logger.info("Prefilling stage finished; enabling token-1 preload")
            else:
                # normal case, on-the-fly loading
                if self.model_config.num_experts != self.num_workers:
                    return

                # special handling for case when num_experts == num_workers
                if not has_next_chunk:
                    expert_uid = (self.last_calc_layer + 1, self.w_idx)
                    logger.verbose(f"Prefilling stage loading {expert_uid}")
                    with no_logging():
                        self._trace_context = {
                            "layer_idx": expert_uid[0],
                            "phase": "prefill",
                            "load_reason": "prefill_next_layer",
                            "expert_uid": list(expert_uid),
                            "last_calc_layer": self.last_calc_layer,
                        }
                        self.load_expert(expert_uid, self.experts)
                return

        # Load only the prediction for the immediately following main
        # token/layer. Predictions farther ahead remain queued without
        # evicting the one expert that will be needed next.
        while self.loading_queue.qsize() > 0:
            # Inspect the head without removing/reinserting it. The old
            # get/put path emitted thousands of "put back" events while the
            # request was simply waiting for its future layer.
            with self.loading_queue.mutex:
                if not self.loading_queue.queue:
                    break
                target_token_idx, layer_idx, expert_idx = self.loading_queue.queue[0]
            if self.last_calc_layer + self.num_groups < self.model_config.num_hidden_layers:
                expected = (
                    self.last_calc_token_idx,
                    self.last_calc_layer + self.num_groups,
                )
            else:
                expected = (self.last_calc_token_idx + 1, 0)
            candidate = (target_token_idx, layer_idx)
            if candidate == expected:
                self.loading_queue.get_nowait()
                logger.debug(
                    f"Last calc token/layer: {self.last_calc_token_idx}/"
                    f"{self.last_calc_layer}, preload {(layer_idx, expert_idx)} "
                    f"for main token {target_token_idx}"
                )
                self._trace_context = {
                    "token_idx": target_token_idx,
                    "layer_idx": layer_idx,
                    "phase": "decode",
                    "load_reason": "preload_queue",
                    "expert_uid": [layer_idx, expert_idx],
                    "last_calc_layer": self.last_calc_layer,
                }
                self.load_expert((layer_idx, expert_idx), self.experts)
                self.preload_stats["loaded"] += 1
                trace_instant(
                    "preload loaded",
                    "preload_decision",
                    track="preload",
                    args={
                        "expert_uid": [layer_idx, expert_idx],
                        "target_main_token_idx": target_token_idx,
                        "last_calc_layer": self.last_calc_layer,
                        "last_calc_token_idx": self.last_calc_token_idx,
                        "queue_size": self.loading_queue.qsize(),
                    },
                )
            elif candidate < expected:
                self.loading_queue.get_nowait()
                # dropped loading requests for old layers, no need to load
                self.preload_stats["dropped_old"] += 1
                trace_instant(
                    "preload dropped old",
                    "preload_decision",
                    track="preload",
                    args={
                        "expert_uid": [layer_idx, expert_idx],
                        "target_main_token_idx": target_token_idx,
                        "last_calc_layer": self.last_calc_layer,
                        "last_calc_token_idx": self.last_calc_token_idx,
                    },
                )
                logger.verbose(f"Dropping old loading request for {(layer_idx, expert_idx)}")
            else:
                # It belongs to a future layer and remains at the queue head.
                break

    def get_experts_to_load(
        self,
        worker_idx: int,
        selected_experts: torch.Tensor,
        *,
        placement: str = "sorted",
    ) -> List[int]:
        """
        Get the experts to load for the current worker given the selected experts.
        Args:
            worker_idx: (`int`): The index of the worker.
            selected_experts: (`torch.Tensor(batch_size, num_experts_per_tok)`)
        Returns:
            experts_to_load: (`List[int]`): The experts to load for the worker.

        Example:
        selected_experts = [ [1, 3, 4, 5, 7, 9, 10, 12],
                             [2, 4, 5, 6, 8, 10, 11, 13] ],
        worker_idx = 0, group_size = 4 (num_experts_per_tok = 4)
        unique_experts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        return [1, 5, 9, 13]
        """
        group_size = getattr(
            self, "worker_group_size", self.model_config.num_experts_per_tok
        )
        placement_fn = (
            load_by_rank_placement
            if str(placement).strip().lower() == "ranked"
            else load_by_index_placement
        )
        worker_to_experts, _ = placement_fn(
            selected_experts.reshape(-1).tolist(), group_size
        )
        return list(worker_to_experts.get(worker_idx, []))

    def get_experts_to_run(
        self,
        worker_idx: int,
        selected_experts: torch.Tensor,
        message: Dict[str, Any],
    ) -> Generator[Tuple[ExpertUid, bool], None, None]:
        """
        Get the experts to load for the current worker given the selected experts.
        Args:
            worker_idx: (`int`): The index of the worker.
            selected_experts: (`torch.Tensor(batch_size, num_experts_per_tok)`)
            message: (`Dict[str, Any]`): The message from the main worker.
        Returns:
            experts_to_run: (`List[int]`): The experts to run for the worker.
        """
        layer_idx = message["layer_idx"]

        is_warmup = message.get("is_warmup", False)
        if is_warmup:
            yield random.choice(list(self.experts.keys())), True
            return

        # if load on the fly, load and yield the expert uid
        if message.get("load_by_index", False):
            experts_to_run = self.get_experts_to_load(worker_idx, selected_experts)
            for expert_idx in experts_to_run:
                expert_uid = (layer_idx, expert_idx)
                preload_hit = (
                    expert_uid in self.experts
                    or expert_uid in self.fixed_experts
                    or expert_uid in self.expert_load_events
                )
                if not preload_hit:
                    logger.debug(f"Load {expert_uid} on worker {worker_idx}")
                    self._trace_context = {
                        "token_idx": message.get("token_idx"),
                        "layer_idx": layer_idx,
                        "phase": "prefill" if message.get("is_prefilling", self.is_prefilling) else "decode",
                        "load_reason": "load_by_index",
                        "expert_uid": list(expert_uid),
                    }
                    self.load_expert(expert_uid, self.experts)
                yield expert_uid, preload_hit
            return

        # check the run time loading message, load the expert and run
        rt_info = message.get("experts_to_load", {}).get(str(worker_idx), [])
        assert len(rt_info) > 0, f"No designated expert to run for worker {worker_idx}"
        for expert_idx, status in rt_info:
            if status == "idle":
                continue
            elif status in {"correct", "missed"}:
                # Expert should be loaded
                expert_uid = (layer_idx, expert_idx)
                preload_hit = (
                    expert_uid in self.experts
                    or expert_uid in self.fixed_experts
                    or expert_uid in self.expert_load_events
                )
                if not preload_hit:  # load if not loaded / loading
                    logger.debug(f"Load {expert_uid} on worker {worker_idx}")
                    self._trace_context = {
                        "token_idx": message.get("token_idx"),
                        "layer_idx": layer_idx,
                        "phase": "prefill" if message.get("is_prefilling", self.is_prefilling) else "decode",
                        "load_reason": f"run_request_{status}",
                        "expert_uid": list(expert_uid),
                    }
                    self.load_expert(expert_uid, self.experts)
                yield expert_uid, preload_hit

