"""Causal weekly alarm engine shared by every threshold policy.

truth[i, t]:  0  normal
             -1  ignored (repair / not assessable): no alarms counted
             v>0 inside the lead window or duration of fault number v-1
An *event* is a k-of-m alarm start (the proposal's unit).
A *ticket* is an inspection: raised at an alarm start, and raised again every
R steps while the alarm persists. At most one per turbine per R steps.
"""
from dataclasses import dataclass, field
import numpy as np
from numba import njit

WEEK = 1008                       # 10-minute steps
B_PER_MONTH = 7 / 30.4375         # weekly share of a per-month budget


@dataclass
class Fleet:
    scores: np.ndarray            # (n_turbines, T), NaN = no score
    truth: np.ndarray             # int32, same shape
    faults: list = field(default_factory=list)   # (turbine, start_of_lead, onset)

    @property
    def weeks(self):
        return self.scores.shape[1] // WEEK


@njit(cache=True)
def _span(S, t0, t1, tau, k, m, R, exc, cnt, active, last, ev, tk, on):
    for i in range(S.shape[0]):
        for t in range(t0, t1):
            e = S[i, t] > tau[i]          # NaN compares False
            exc[i, t] = e
            cnt[i] += e
            if t >= m:
                cnt[i] -= exc[i, t - m]
            a = cnt[i] >= k and tau[i] < np.inf
            on[i, t] = a
            if a:
                if not active[i]:
                    ev[i, t] = 1
                if t - last[i] >= R:
                    tk[i, t] = 1
                    last[i] = t
            active[i] = a


@njit(cache=True)
def _span_counter(S, normal, t0, t1, tau, thr, cmax, R, cnt, active, last, ev, tk, on):
    """Alarm rule of the EnergyFaultDetector package (criticality counter): +1 for an anomaly and -1 otherwise in
    normal operation, no change outside it, kept in [0, cmax]; alarm while the counter is >= thr."""
    for i in range(S.shape[0]):
        for t in range(t0, t1):
            if normal[i, t]:
                cnt[i] = max(0, min(cmax, cnt[i] + (1 if S[i, t] > tau[i] else -1)))
            a = cnt[i] >= thr and tau[i] < np.inf
            on[i, t] = a
            if a:
                if not active[i]:
                    ev[i, t] = 1
                if t - last[i] >= R:
                    tk[i, t] = 1
                    last[i] = t
            active[i] = a


@njit(cache=True)
def _static_counts(S, truth, grid, k, m, R, W):
    """False tickets per (tau, turbine, week) for each fixed threshold."""
    n, T = S.shape
    out = np.zeros((len(grid), n, W), np.int16)
    for g in range(len(grid)):
        for i in range(n):
            c = 0
            last = -R
            for t in range(W * 1008):
                c += S[i, t] > grid[g]
                if t >= m:
                    c -= S[i, t - m] > grid[g]
                if c >= k and t - last >= R:
                    last = t
                    if truth[i, t] == 0:
                        out[g, i, t // 1008] += 1
    return out


def static_counts(fleet, grid, k, m, R=WEEK):
    return _static_counts(fleet.scores, fleet.truth, np.asarray(grid, float), k, m, R, fleet.weeks)


def simulate(fleet, policy, k, m, R=WEEK, start=0, label_rate=1.0, seed=0, counter=None):
    """Run `policy` week by week from week `start`. Returns weekly arrays.
    counter=(thr, cmax, normal) replaces the k-of-m rule by the criticality counter."""
    S, tr = fleet.scores, fleet.truth
    n, T = S.shape
    W = fleet.weeks
    exc, on, ev, tk = (np.zeros((n, T), np.uint8) for _ in range(4))
    cnt = np.zeros(n, np.int64)
    active = np.zeros(n, np.bool_)
    last = np.full(n, -10**9)
    onset_week = np.array([f[2] // WEEK for f in fleet.faults] + [0])
    rng = np.random.default_rng(seed)
    fa_ev, fa_tk, taus = (np.zeros(W) for _ in range(3))
    refunds = np.zeros(W + 1)
    for w in range(start, W):
        a, b = w * WEEK, (w + 1) * WEEK
        tau = np.broadcast_to(np.asarray(policy.threshold(w), float), (n,)).copy()
        if counter is None:
            _span(S, a, b, tau, k, m, R, exc, cnt, active, last, ev, tk, on)
        else:
            _span_counter(S, counter[2], a, b, tau, counter[0], counter[1], R, cnt, active, last, ev, tk, on)
        t_ = tr[:, a:b]
        nw = max(1, (np.isfinite(S[:, a:b]).any(1) | tk[:, a:b].any(1)).sum())    # turbines in service
        fa_ev[w] = (ev[:, a:b] * (t_ == 0)).sum() / nw
        fa_tk[w] = (tk[:, a:b] * (t_ == 0)).sum() / nw
        taus[w] = np.median(tau)
        ii, tt = np.nonzero(tk[:, a:b] * (t_ > 0))
        for i, t in zip(ii, tt):          # confirmed true only once the fault shows
            if rng.random() < label_rate:
                refunds[min(max(onset_week[t_[i, t] - 1], w), W)] += 1 / nw
        policy.update(w, events=fa_ev[w], tickets=fa_tk[w] + len(ii) / nw, refunds=refunds[w])
    det, lead = [], []
    for (i, a, b) in fleet.faults:
        if a < start * WEEK:
            continue
        h = np.flatnonzero(tk[i, a:b])
        det.append(len(h) > 0)
        lead.append((b - a - h[0]) / 144 if len(h) else np.nan)
    sl = slice(start * WEEK, W * WEEK)
    nm = tr[:, sl] == 0
    return dict(events=fa_ev[start:], tickets=fa_tk[start:], tau=taus[start:],
                alarm_time=float(on[:, sl][nm].mean()), detected=np.array(det, bool),
                lead=np.array(lead), tk=tk, on=on)
