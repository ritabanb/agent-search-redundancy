import pytest

from cache import interleave, per_session_hit_rate, shared_hit_rate


def test_shared_cache_evicts_the_least_recently_used_query():
    # room for 2: the hit on a makes b the oldest, so c evicts b; a still hits, b misses
    assert shared_hit_rate(["a", "b", "a", "c", "a", "b"], capacity=2) == pytest.approx(2 / 6)
    # evicting the oldest insertion instead would drop a and give 1 hit
    assert shared_hit_rate(["a", "b", "a", "c", "a"], capacity=2) == pytest.approx(2 / 5)


def test_large_shared_cache_misses_only_first_occurrences():
    assert shared_hit_rate(["a", "b", "a", "b", "b"], capacity=1000) == pytest.approx(3 / 5)


def test_per_session_cache_does_not_share_between_sessions():
    # a appears in both sessions, but only the copy inside the first session hits
    assert per_session_hit_rate([["a", "b", "a"], ["a", "c"]]) == pytest.approx(1 / 5)


def test_interleaving_keeps_session_order_and_limits_active_sessions():
    sessions = [[(s, i) for i in range(n)] for s, n in enumerate([3, 1, 4, 2, 5, 1, 2])]
    for seed in range(20):
        stream = interleave(sessions, active=2, seed=seed)
        assert sorted(stream) == sorted(q for s in sessions for q in s)
        where = {s: [t for t, q in enumerate(stream) if q[0] == s] for s in range(7)}
        assert all([stream[t][1] for t in ts] == list(range(len(ts))) for ts in where.values())
        assert max(sum(ts[0] <= t <= ts[-1] for ts in where.values()) for t in range(len(stream))) <= 2


def test_interleaving_mixes_sessions_and_depends_only_on_the_seed():
    sessions = [[(s, i) for i in range(20)] for s in range(50)]
    stream = interleave(sessions, active=10, seed=0)
    switches = sum(a[0] != b[0] for a, b in zip(stream, stream[1:])) / (len(stream) - 1)
    assert switches > 0.8  # with 10 active sessions, 9 in 10 steps should change session
    assert stream == interleave(sessions, active=10, seed=0)
    assert stream != interleave(sessions, active=10, seed=1)
