"""Selection policies over a bounded relevance-ordered pool."""

from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite


def diversify(pool, strength, limit):
    """Discount repeated leaf categories. Never compare raw scores across rankers."""
    pending = list(enumerate(pool))
    counts = Counter()
    chosen = []

    def priority(pair):
        i, c = pair
        return 1 / (10 + i) - strength * counts[c.payload.get("category_id")] / 10

    while pending and len(chosen) < limit:
        best = max(pending, key=priority)
        pending.remove(best)
        candidate = best[1]
        counts[candidate.payload.get("category_id")] += 1
        chosen.append(candidate)
    return chosen


def bundle(pool, budget_cents, max_items, excluded_category):
    """Multiple-choice knapsack. Keep the cheapest path per (size, rank sum)."""
    groups = defaultdict(list)
    for i, c in enumerate(pool):
        cat = c.payload.get("category_id")
        price = c.payload.get("price_normalized")
        if (
            cat is None
            or cat == excluded_category
            or not isinstance(price, (int, float))
            or not isfinite(price)
        ):
            continue
        cents = int((Decimal(str(price)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        if 0 < cents <= budget_cents:
            groups[cat].append((i, cents))
    states = {(0, 0): (0, ())}
    for options in groups.values():
        updated = states.copy()
        for (size, ranks), (spent, path) in states.items():
            if size >= max_items:
                continue
            for i, cost in options:
                new_cost = spent + cost
                key = (size + 1, ranks + i)
                if new_cost <= budget_cents and (key not in updated or new_cost < updated[key][0]):
                    updated[key] = (new_cost, path + ((i, cost),))
        states = updated
    best = min(states, key=lambda k: (-k[0], k[1]))
    spent, path = states[best]
    return spent, [(pool[i], cost) for i, cost in sorted(path)]
