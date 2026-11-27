"""Tests for LoRA Adapter Hot-Swap Scheduler."""
import unittest
from lora_adapter_hot_swap_scheduler.core import LoRAHotSwapScheduler, LoRARequest


class TestLoRAHotSwapScheduler(unittest.TestCase):
    def test_coalesces_same_adapter_to_minimize_swaps(self):
        sched = LoRAHotSwapScheduler(gpu_slots=1, swap_cost_ms=30.0, token_time_ms=0.5, max_batch_size=4)
        sched.submit(LoRARequest("r1", "alpha", 0.0, 500.0, 40))
        sched.submit(LoRARequest("r2", "beta", 0.0, 500.0, 40))
        sched.submit(LoRARequest("r3", "alpha", 0.0, 500.0, 40))
        decision = sched.schedule(start_time=0.0)
        self.assertEqual(decision.swaps, 2)
        self.assertEqual(len(decision.batches), 2)
        self.assertEqual(set(decision.batches[0]), {"r1", "r3"})
        self.assertEqual(decision.batches[1], ["r2"])

    def test_urgent_sla_preempts_resident_adapter(self):
        sched = LoRAHotSwapScheduler(gpu_slots=1, swap_cost_ms=20.0, token_time_ms=1.0, max_batch_size=4)
        # Warm slot with adapter-a
        sched.submit(LoRARequest("warm", "adapter-a", 0.0, 500.0, 10))
        sched.schedule(start_time=0.0)

        # Now adapter-a has plenty of slack, but adapter-b has a tight deadline
        sched.submit(LoRARequest("slow-a", "adapter-a", 100.0, 900.0, 20))
        sched.submit(LoRARequest("urgent-b", "adapter-b", 100.0, 145.0, 20))
        decision = sched.schedule(start_time=100.0)
        self.assertEqual(decision.batches[0], ["urgent-b"])
        self.assertEqual(decision.sla_breaches, [])

    def test_batch_size_cap_and_lru_eviction(self):
        sched = LoRAHotSwapScheduler(gpu_slots=2, swap_cost_ms=10.0, token_time_ms=1.0, max_batch_size=2)
        for i in range(5):
            sched.submit(LoRARequest(f"a{i}", "adapter-a", 0.0, 500.0, 10))
        sched.submit(LoRARequest("b0", "adapter-b", 0.0, 500.0, 10))
        sched.submit(LoRARequest("c0", "adapter-c", 0.0, 500.0, 10))
        decision = sched.schedule(start_time=0.0)
        for batch in decision.batches:
            self.assertLessEqual(len(batch), 2)
        self.assertEqual(decision.total_requests, 7)
        self.assertLessEqual(len(sched.loaded_adapters()), 2)

    def test_error_paths_and_empty_queue(self):
        with self.assertRaises(ValueError):
            LoRAHotSwapScheduler(gpu_slots=0)
        with self.assertRaises(ValueError):
            LoRAHotSwapScheduler(max_batch_size=0)
        sched = LoRAHotSwapScheduler()
        empty = sched.schedule()
        self.assertEqual(empty.total_requests, 0)
        self.assertEqual(empty.swaps, 0)
        sched.submit(LoRARequest("dup", "a", 0.0, 100.0, 10))
        with self.assertRaises(ValueError):
            sched.submit(LoRARequest("dup", "a", 0.0, 100.0, 10))
