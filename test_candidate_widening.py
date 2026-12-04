"""Selected existing checks from tests/test_prediction_accuracy.py and test_prediction_placement.py."""
import unittest
from types import SimpleNamespace
import torch
from shadow_candidates import widen_preload_candidates
from expert_placement import MainWorker, load_by_rank_placement


class CandidateWideningTests(unittest.TestCase):
    def test_shadow_candidates_extend_top_k_without_changing_its_prefix(self):
        selected = torch.tensor([[4, 1, 3, 0, 7, 2, 6, 5]])
        logits = torch.tensor(
            [[0.9, 1.0, 0.8, 1.1, 1.2, 0.7, 0.6, 0.5, 2.0, 1.5, 0.4]]
        )

        widened = widen_preload_candidates(selected, logits, 10)

        self.assertTrue(torch.equal(widened[:, :8], selected))
        self.assertEqual(widened.tolist(), [[4, 1, 3, 0, 7, 2, 6, 5, 8, 9]])
        self.assertTrue(
            torch.equal(widen_preload_candidates(selected, logits, 8), selected)
        )

    def test_shadow_candidate_width_rejects_values_below_execution_top_k(self):
        with self.assertRaisesRegex(ValueError, "smaller than execution top-k"):
            widen_preload_candidates(
                torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]]),
                torch.arange(12, dtype=torch.float32).reshape(1, 12),
                7,
            )

    def make_worker(self) -> MainWorker:
        worker = MainWorker.__new__(MainWorker)
        worker.comm = SimpleNamespace(expert_worker_ranks=list(range(1, 9)))
        worker._tcp_fallback_suspect_worker_ranks = set()
        return worker

    def test_top_ten_surplus_candidates_are_idle_not_executable(self):
        worker = self.make_worker()
        worker.comm.expert_worker_ranks = list(range(1, 11))
        predicted = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        actual = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        worker2expert, expert2worker = worker.correct_shadow_pred(predicted, actual)

        self.assertEqual(set(expert2worker), set(actual.reshape(-1).tolist()))
        self.assertEqual(worker2expert["0"], [(-1, "idle")])
        self.assertEqual(worker2expert["9"], [(-1, "idle")])
        for expert in range(1, 9):
            self.assertEqual(worker2expert[str(expert)], [(expert, "correct")])

    def test_shifted_set_preserves_seven_preloaded_workers(self):
        worker = self.make_worker()
        predicted = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
        actual = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        worker2expert, expert2worker = worker.correct_shadow_pred(predicted, actual)

        self.assertEqual(expert2worker[1], 1)
        self.assertEqual(expert2worker[7], 7)
        self.assertEqual(expert2worker[8], 0)
        self.assertEqual(worker2expert["0"], [(8, "missed")])
        for expert in range(1, 8):
            self.assertEqual(worker2expert[str(expert)], [(expert, "correct")])

    def test_mapping_is_deterministic_with_multiple_misses(self):
        worker = self.make_worker()
        predicted = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
        actual = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])

        worker2expert, expert2worker = worker.correct_shadow_pred(predicted, actual)

        self.assertEqual(worker2expert["0"], [(8, "missed")])
        self.assertEqual(worker2expert["1"], [(9, "missed")])
        self.assertEqual(expert2worker[8], 0)
        self.assertEqual(expert2worker[9], 1)

    def test_ranked_greater_than_k_keeps_surplus_on_extra_workers(self):
        ranked = [40, 3, 91, 7, 62, 12, 81, 1, 55, 9]
        worker_to_experts, expert_to_worker = load_by_rank_placement(ranked, 10)

        self.assertEqual(
            [worker_to_experts[idx] for idx in range(10)],
            [[expert_idx] for expert_idx in ranked],
        )
        self.assertEqual(expert_to_worker[55], 8)
        self.assertEqual(expert_to_worker[9], 9)


if __name__ == "__main__":
    unittest.main()
