"""Stateful real-time scorer: the same TemporalGraphState as training, one event at a time."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ring_sentinel.features.temporal_graph import ENTITIES, TemporalGraphState, label_arrivals, validate_events
from ring_sentinel.models.train import Model


class StreamingScorer:
    def __init__(self, model: Model) -> None:
        self.model = model
        self.state = TemporalGraphState()

    def on_chargeback(self, ids: tuple, t: float) -> None:
        self.state.apply_label(ids, t)

    def observe(self, t: float, amount: float, ids: tuple) -> None:
        """Ingest an event without scoring it (state warm-up / replay)."""
        self.state.update(t, amount, ids)

    def score(self, t: float, amount: float, ids: tuple) -> tuple[float, int, int]:
        """Returns (P(fraud), feature ns, inference ns). The state update is included in feature ns."""
        t0 = time.perf_counter_ns()
        row = self.state.features(t, amount, ids)
        t1 = time.perf_counter_ns()
        p = float(self.model.predict(np.array([row]), num_threads=1)[0])
        t2 = time.perf_counter_ns()
        self.state.update(t, amount, ids)
        t3 = time.perf_counter_ns()
        return p, (t1 - t0) + (t3 - t2), t2 - t1


def benchmark(events: pd.DataFrame, model: Model, score_from: float, n_score: int = 5000) -> tuple[dict, np.ndarray, np.ndarray]:
    """Replay events < score_from silently, then score the next n_score events one by one.

    Returns latency percentiles in ms, the scored event_ids and the streaming probabilities.
    """
    validate_events(events)
    ev = events.sort_values(["ts", "event_id"], kind="mergesort")
    arr = label_arrivals(events)
    a_cb = arr["chargeback_ts"].tolist()
    a_ids = list(zip(*(arr[k].astype(np.int64).tolist() for k in ENTITIES)))
    ids = list(zip(*(ev[k].astype(np.int64).tolist() for k in ENTITIES)))
    ts, amount, eid = ev["ts"].tolist(), ev["amount"].astype(np.float64).tolist(), ev["event_id"].to_numpy()

    sc = StreamingScorer(model)
    feat_ns, inf_ns, probs, scored, ap = [], [], [], [], 0
    for i, t in enumerate(ts):
        while ap < len(a_cb) and a_cb[ap] < t:
            sc.on_chargeback(a_ids[ap], a_cb[ap])
            ap += 1
        if t < score_from:
            sc.observe(t, amount[i], ids[i])
            continue
        p, f, n = sc.score(t, amount[i], ids[i])
        probs.append(p), feat_ns.append(f), inf_ns.append(n), scored.append(eid[i])
        if len(probs) == n_score:
            break

    f, n = np.array(feat_ns) / 1e6, np.array(inf_ns) / 1e6
    pct = lambda a: {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}  # noqa: E731
    lat = {"n": len(probs), "total_ms": pct(f + n), "feature_update_ms": pct(f), "inference_ms": pct(n)}
    return lat, np.array(scored), np.array(probs)
