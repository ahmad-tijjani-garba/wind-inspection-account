import numpy as np
from .engine import B_PER_MONTH


class Static:
    def __init__(self, tau): self.tau = tau
    def threshold(self, w): return self.tau
    def update(self, w, **k): pass


class Proposed(Static):
    """The proposal's rule, verbatim: log tau += eta (FA_events - beta/4)."""
    def __init__(self, tau, beta, eta): self.tau, self.b, self.eta = tau, beta / 4, eta
    def update(self, w, events, **k): self.tau *= np.exp(self.eta * (events - self.b))


class Rolling:
    """Trailing-window recalibration: lowest tau on `grid` whose past false-ticket
    rate met the budget. Stops `gap` weeks back so that all labels are known."""
    def __init__(self, counts, grid, beta, window=26, gap=2, fallback=None):
        c = counts.mean(1).astype(float)                       # (grid, week)
        self.cs = np.concatenate([np.zeros((len(grid), 1)), c.cumsum(1)], 1)
        self.grid, self.b = np.asarray(grid), beta * B_PER_MONTH
        self.window, self.gap, self.fallback = window, gap, fallback
    def threshold(self, w):
        hi = w - self.gap
        lo = max(0, hi - self.window)
        if hi - lo < 8:
            return self.fallback if self.fallback is not None else self.grid[-1]
        rate = (self.cs[:, hi] - self.cs[:, lo]) / (hi - lo)
        bad = np.flatnonzero(rate > self.b)                    # rate need not be monotone
        return self.grid[min(bad[-1] + 1, len(self.grid) - 1)] if len(bad) else self.grid[0]
    def update(self, w, **k): pass


class Ledger:
    """Budget ledger around ANY base policy.

    debt_{w+1} = max(0, debt_w + tickets_w - refunds_w - b)   [tickets per turbine]
    tau_w = base_w * exp(gain * debt_w);   tau_w = inf while debt_w >= cap.

    Tickets count as false until confirmed true, so late or missing labels can
    only make it more conservative. For every score sequence, over the FIRST V weeks:
    sum(false tickets) <= b V + cap + M,  M = max tickets/turbine-week.
    For a later window add the refunds made in it for tickets raised before it.
    """
    def __init__(self, base, beta, cap=0.5, gain=1.0):
        self.base, self.b, self.cap, self.gain = base, beta * B_PER_MONTH, cap, gain
        self.debt, self.muted = 0.0, 0
    def threshold(self, w):
        if self.debt >= self.cap:
            self.muted += 1
            return np.inf
        return np.asarray(self.base.threshold(w)) * np.exp(self.gain * self.debt)
    def update(self, w, tickets, refunds, **k):
        self.debt = max(0.0, self.debt + tickets - refunds - self.b)
        self.base.update(w, tickets=tickets, refunds=refunds, **k)


class Tracker(Ledger):
    """Final method: the proposal's log-threshold integrator, driven by tickets, with the
    correct weekly budget, inside the ledger's hard cap (so the same bound holds).
        x_{w+1} = max(-floor, x_w + eta (tickets_w - refunds_w - b));  tau_w = base_w exp(x_w)
    """
    def __init__(self, base, beta, eta=0.3, cap=0.5, floor=1.0):
        super().__init__(base, beta, cap, 0.0); self.eta, self.floor, self.x = eta, floor, 0.0
    def threshold(self, w):
        return super().threshold(w) * np.exp(self.x)
    def update(self, w, tickets, refunds, **k):
        self.x = max(-self.floor, self.x + self.eta * (tickets - refunds - self.b))
        super().update(w, tickets=tickets, refunds=refunds, **k)
