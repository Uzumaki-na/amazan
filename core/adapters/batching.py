"""Bounded, model-local inference batches with optional exact-input memoization."""

import asyncio
from collections import OrderedDict, deque
from time import perf_counter

from core.timing import count, current


class BusyError(RuntimeError):
    """The model's waiting queue is full."""


class Batcher:
    def __init__(self, max_items, max_waiting=64, *, cache_size=0, name="model"):
        if min(max_items, max_waiting) < 1 or cache_size < 0:
            raise ValueError("Invalid inference limits")
        self.max_items = max_items
        self.max_waiting = max_waiting
        self.cache_size = cache_size
        self.name = name
        self.cache = OrderedDict()
        self.pending = deque()
        self.worker = None

    async def submit(self, fn, items):
        """Cacheable inputs and their scorer must be hashable. Never cache failed results."""
        if not items:
            return []
        if len(items) > self.max_items:
            results = []
            for start in range(0, len(items), self.max_items):
                results.extend(await self.submit(fn, items[start : start + self.max_items]))
            return results
        if self.cache_size and all((fn, item) in self.cache for item in items):
            count(self.name + "_hits", len(items))
            return [self._hit((fn, item)) for item in items]
        if len(self.pending) >= self.max_waiting:
            count(self.name + "_rejected")
            raise BusyError("Inference queue full")
        future = asyncio.get_running_loop().create_future()
        self.pending.append((fn, items, future, perf_counter(), current.get()))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain())
        return await future

    def _hit(self, key):
        self.cache.move_to_end(key)
        return self.cache[key]

    async def _compute(self, fn, items):
        if not self.cache_size:
            result = await asyncio.to_thread(fn, items)
        else:
            missing = list(dict.fromkeys(item for item in items if (fn, item) not in self.cache))
            fresh = list(await asyncio.to_thread(fn, missing)) if missing else []
            if len(fresh) != len(missing):
                raise ValueError("Inference batch returned the wrong number of items")
            new = dict(zip(missing, fresh, strict=True))
            result = [new[item] if item in new else self.cache[(fn, item)] for item in items]
        if len(result) != len(items):
            raise ValueError("Inference batch returned the wrong number of items")
        return result

    async def _drain(self):
        while self.pending:
            fn = self.pending[0][0]
            items = []
            spans = []
            while self.pending:
                scorer, group, future, start, trace = self.pending[0]
                if scorer != fn or len(items) + len(group) > self.max_items:
                    break
                self.pending.popleft()
                if future.cancelled():
                    continue
                if trace is not None:
                    trace.seconds[self.name + "_queue"] += perf_counter() - start
                    if self.cache_size:
                        hits = sum((fn, item) in self.cache for item in group)
                        trace.counts[self.name + "_hits"] += hits
                        trace.counts[self.name + "_misses"] += len(group) - hits
                spans.append((future, len(items), len(items) + len(group)))
                items.extend(group)
            if not items:
                continue
            try:
                outputs = await self._compute(fn, items)
                if self.cache_size:
                    for item, value in zip(items, outputs, strict=True):
                        self.cache[(fn, item)] = value
                        self.cache.move_to_end((fn, item))
                        if len(self.cache) > self.cache_size:
                            self.cache.popitem(last=False)
                for future, start, end in spans:
                    if not future.done():
                        future.set_result(outputs[start:end])
            except Exception as exc:
                for future, _, _ in spans:
                    if not future.done():
                        future.set_exception(exc)
