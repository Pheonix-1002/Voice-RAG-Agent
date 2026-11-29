"""Per-stage latency tracking with p50 / p95 reporting."""
import time
from collections import defaultdict


class LatencyTracker:
    def __init__(self):
        self.spans = defaultdict(list)

    def record(self, stage, started_at):
        self.spans[stage].append((time.perf_counter() - started_at) * 1000)

    def p(self, stage, q):
        vals = sorted(self.spans.get(stage, []))
        if not vals:
            return None
        idx = min(int(len(vals) * q), len(vals) - 1)
        return vals[idx]

    def report(self):
        out = {}
        for stage in self.spans:
            out[stage] = {"p50": self.p(stage, 0.5), "p95": self.p(stage, 0.95)}
        return out
