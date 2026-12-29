"""Request-local timing, also usable in the absence of an HTTP request."""

from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter


@dataclass
class Trace:
    seconds: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)


current: ContextVar[Trace | None] = ContextVar("amazan_trace", default=None)


def count(event, amount=1):
    trace = current.get()
    if trace is not None:
        trace.counts[event] += amount


def timed(stage):
    def wrap(fn):
        @wraps(fn)
        async def measure(*args, **kwargs):
            trace = current.get()
            if trace is None:
                return await fn(*args, **kwargs)
            start = perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                trace.seconds[stage] += perf_counter() - start

        return measure

    return wrap
