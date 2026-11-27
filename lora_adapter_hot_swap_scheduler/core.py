"""Multi-tenant LoRA adapter batch scheduler with LRU cache affinity and SLA guards."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class LoRARequest:
    request_id: str
    adapter_id: str
    arrival_time: float
    sla_deadline: float
    tokens: int
    priority: int = 0


@dataclass
class ScheduleDecision:
    batches: List[List[str]]
    swaps: int
    cache_hits: int
    sla_breaches: List[str]
    total_requests: int
    total_time_ms: float
    timeline: List[Dict[str, Any]]


class LoRAHotSwapScheduler:
    """Balances GPU LoRA slot locality against strict per-request SLA deadlines."""

    def __init__(
        self,
        gpu_slots: int = 2,
        swap_cost_ms: float = 20.0,
        token_time_ms: float = 0.5,
        max_batch_size: int = 8,
    ) -> None:
        if gpu_slots <= 0:
            raise ValueError("gpu_slots must be > 0")
        if swap_cost_ms < 0 or token_time_ms <= 0:
            raise ValueError("swap_cost_ms must be >= 0 and token_time_ms > 0")
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")
        self.gpu_slots = gpu_slots
        self.swap_cost_ms = swap_cost_ms
        self.token_time_ms = token_time_ms
        self.max_batch_size = max_batch_size
        self._queue: List[LoRARequest] = []
        self._seen_ids: set = set()
        self._loaded: "OrderedDict[str, None]" = OrderedDict()

    def submit(self, request: LoRARequest) -> None:
        if not request.request_id or not request.adapter_id:
            raise ValueError("request_id and adapter_id must be non-empty")
        if request.tokens <= 0:
            raise ValueError("tokens must be positive")
        if request.request_id in self._seen_ids:
            raise ValueError(f"Duplicate request_id: {request.request_id}")
        self._seen_ids.add(request.request_id)
        self._queue.append(request)

    def loaded_adapters(self) -> List[str]:
        return list(self._loaded.keys())

    def _exec_ms(self, batch: List[LoRARequest]) -> float:
        return max(r.tokens for r in batch) * self.token_time_ms

    def _pick_next_adapter(self, pending: List[LoRARequest], now: float) -> str:
        by_adapter: Dict[str, List[LoRARequest]] = defaultdict(list)
        for req in pending:
            by_adapter[req.adapter_id].append(req)

        # Urgency threshold: if any request's slack is less than 2x swap cost + its own exec,
        # prioritize earliest-deadline adapter to protect SLA.
        urgent: List[LoRARequest] = []
        for req in pending:
            projected_finish = max(now, req.arrival_time) + (
                0.0 if req.adapter_id in self._loaded else self.swap_cost_ms
            ) + req.tokens * self.token_time_ms
            slack = req.sla_deadline - projected_finish
            if slack <= max(self.swap_cost_ms * 1.5, 10.0):
                urgent.append(req)

        if urgent:
            urgent.sort(key=lambda r: (r.sla_deadline, -r.priority, 0 if r.adapter_id in self._loaded else 1))
            return urgent[0].adapter_id

        # Prefer resident adapters first to avoid swap thrashing
        resident = [aid for aid in by_adapter if aid in self._loaded]
        if resident:
            resident.sort(
                key=lambda aid: (
                    min(r.sla_deadline for r in by_adapter[aid]),
                    -len(by_adapter[aid]),
                    aid,
                )
            )
            return resident[0]

        # Cold load: pick adapter with earliest deadline and largest coalescable batch
        cold = list(by_adapter.keys())
        cold.sort(
            key=lambda aid: (
                min(r.sla_deadline for r in by_adapter[aid]),
                -len(by_adapter[aid]),
                aid,
            )
        )
        return cold[0]

    def schedule(self, start_time: Optional[float] = None) -> ScheduleDecision:
        if not self._queue:
            return ScheduleDecision(
                batches=[],
                swaps=0,
                cache_hits=0,
                sla_breaches=[],
                total_requests=0,
                total_time_ms=0.0,
                timeline=[],
            )

        pending = sorted(self._queue, key=lambda r: (r.arrival_time, r.sla_deadline, r.request_id))
        self._queue = []
        self._seen_ids.clear()

        t = pending[0].arrival_time if start_time is None else start_time
        batches: List[List[str]] = []
        timeline: List[Dict[str, Any]] = []
        sla_breaches: List[str] = []
        swaps = 0
        cache_hits = 0
        total_requests = len(pending)

        while pending:
            arrived = [r for r in pending if r.arrival_time <= t]
            if not arrived:
                t = pending[0].arrival_time
                arrived = [r for r in pending if r.arrival_time <= t]

            adapter_id = self._pick_next_adapter(arrived, t)
            candidates = [r for r in arrived if r.adapter_id == adapter_id]
            candidates.sort(key=lambda r: (r.sla_deadline, -r.priority, r.arrival_time, r.request_id))
            batch = candidates[: self.max_batch_size]
            batch_ids = {r.request_id for r in batch}
            pending = [r for r in pending if r.request_id not in batch_ids]

            swapped = False
            if adapter_id in self._loaded:
                self._loaded.move_to_end(adapter_id)
                cache_hits += len(batch)
            else:
                if len(self._loaded) >= self.gpu_slots:
                    self._loaded.popitem(last=False)
                self._loaded[adapter_id] = None
                swaps += 1
                swapped = True
                t += self.swap_cost_ms

            exec_ms = self._exec_ms(batch)
            batch_start = t
            t += exec_ms
            for req in batch:
                if t > req.sla_deadline:
                    sla_breaches.append(req.request_id)

            ids = [r.request_id for r in batch]
            batches.append(ids)
            timeline.append(
                {
                    "adapter_id": adapter_id,
                    "requests": ids,
                    "swapped": swapped,
                    "start_ms": round(batch_start, 3),
                    "end_ms": round(t, 3),
                }
            )

        origin = timeline[0]["start_ms"] - (self.swap_cost_ms if timeline[0]["swapped"] else 0.0)
        return ScheduleDecision(
            batches=batches,
            swaps=swaps,
            cache_hits=cache_hits,
            sla_breaches=sla_breaches,
            total_requests=total_requests,
            total_time_ms=round(t - origin, 3),
            timeline=timeline,
        )
