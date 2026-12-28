"""Metric 6: one shared cache against a separate cache for each session.

ASQ has no timestamps, so the order in which sessions overlap is simulated.
"""

import random
from collections import OrderedDict


def interleave(sessions, active, seed):
    """Mix sessions into one stream: each next query comes from a random one of the active sessions."""
    rng = random.Random(seed)
    waiting = [iter(s) for s in rng.sample(sessions, len(sessions))]
    total = sum(map(len, sessions))
    running = [waiting.pop() for _ in range(min(active, len(waiting)))]
    ahead = [next(s) for s in running]
    stream = []
    while len(stream) < total:
        i = rng.randrange(len(running))
        stream.append(ahead[i])
        try:
            ahead[i] = next(running[i])
        except StopIteration:
            if waiting:
                running[i] = waiting.pop()
                ahead[i] = next(running[i])
            else:
                running[i], ahead[i] = running[-1], ahead[-1]
                running.pop()
                ahead.pop()
    return stream


def shared_hit_rate(stream, capacity):
    """Least-recently-used cache shared by every session. Rate is over all queries."""
    cache, hits = OrderedDict(), 0
    for query in stream:
        if query in cache:
            hits += 1
            cache.move_to_end(query)
        else:
            cache[query] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits / len(stream)


def per_session_hit_rate(sessions):
    """Unbounded cache for each session: only repeats inside a session hit. Does not depend on order."""
    return sum(len(s) - len(set(s)) for s in sessions) / sum(map(len, sessions))
