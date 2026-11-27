"""CLI for LoRA Adapter Hot-Swap Scheduler."""
import argparse
import json
from .core import LoRAHotSwapScheduler, LoRARequest


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Adapter Hot-Swap Scheduler CLI")
    parser.add_argument("--slots", type=int, default=2, help="GPU LoRA slots")
    parser.add_argument("--swap-ms", type=float, default=20.0, help="Swap latency ms")
    args = parser.parse_args()

    sched = LoRAHotSwapScheduler(gpu_slots=args.slots, swap_cost_ms=args.swap_ms)
    sched.submit(LoRARequest("req-1", "legal", 0.0, 150.0, 60))
    sched.submit(LoRARequest("req-2", "code", 0.0, 150.0, 60))
    sched.submit(LoRARequest("req-3", "legal", 0.0, 150.0, 60))
    decision = sched.schedule(start_time=0.0)
    print(json.dumps(decision.__dict__, indent=2))


if __name__ == "__main__":
    main()
