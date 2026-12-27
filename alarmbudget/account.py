"""Inspection account: spend an inspection budget on the turbines with the strongest evidence.

Every turbine in service earns beta/30.4375 inspections per day into one fleet account that holds at most C.
Each day, turbines are inspected in order of evidence while the balance is at least 1 and the evidence clears a price that falls as the account fills.
When the balance is within one day's income of C the price is zero, so credit is not lost while an eligible turbine exists.

For every evidence sequence and EVERY window [s, e):  N <= income(s, e) + C                              (never floods)
With L(s, e) the credit lost at the cap:                N >= income(s, e) - C - L(s, e)           (never goes silent unless credit is lost)
N counts ALL inspections, so the first bound also holds for false ones. No labels, thresholds or distributional assumptions are used.
"""
import numpy as np
DAY = 144

def capacity(beta, n, months=1.):
    """Months of fleet income, but at least two inspections so that a small fleet can wait for evidence."""
    return max(2., months * beta * n)

def run(ev, service, beta=.5, months=1., rest=7, memory=180, start=0, sharp=1., cap=None, access=None, crew=None, learn=None, works=None, abort=0., price=None, floor=None):
    """ev (n, days): evidence, larger = more unusual, NaN = none. service (n, days): earns income. Returns inspections, balance, income, blocked days.
    access (n, days): turbine can be visited; crew: most visits per day. Both only remove visits, so the upper bound is unaffected.
    works (n, days): False = a planned visit is aborted on the day; it uses a crew slot. All visits of a day are planned in the morning, so its credit stays reserved and returns for the next day.
    abort: credit charged for an aborted visit (0 to 1); with 1 the upper bound covers attempts as well as completed visits.
    price: function (balance / capacity, daily rate) -> share of turbine-days allowed through; None = the rational price of the paper. floor: least evidence for any visit.
    learn: None, ("wait", M) or ("ref", H): what a visit changes for its turbine. wait: doubling waits up to M days, back to `rest` after 60 days beyond the wait without a visit.
    ref: the evidence at the visit becomes the turbine's reference, fading with half-life H days (np.inf: never). Neither needs a label or touches the account."""
    if ev.ndim == 3: return _sensors(ev, service, beta, months, rest, memory, start, cap, access, crew, learn, works, abort, price, floor)
    n, T = ev.shape; C = cap or capacity(beta, n, months); A = C / 2; r = beta / 30.4375
    out, lost = np.zeros((n, T), np.uint8), np.zeros((n, T), np.uint8); bal, inc, blocked = np.zeros(T), np.zeros(T), np.zeros(T, bool); last = np.full(n, -10**9); wait = np.full(n, rest); ref = np.zeros(n); raw = ev; ev = ev.copy() if learn else ev; mode, par = learn or (None, 0)
    for d in range(start, T):
        if mode == "ref": ref *= .5 ** (1 / par); ev[:, d] = raw[:, d] - ref
        if mode == "wait": wait[d - last > wait + 60] = rest
        inc[d] = r * service[:, d].sum(); A = min(C, A + inc[d]); past = ev[:, max(0, d - memory):d]; past = np.sort(past[np.isfinite(past)])
        ok = np.isfinite(ev[:, d]) & service[:, d] & (d - last >= wait); made = 0; back = 0.
        if access is not None: ok &= access[:, d]
        for i in sorted(np.flatnonzero(ok), key=lambda j: -ev[j, d]):
            if A < 1 or (crew is not None and made >= crew) or (floor is not None and ev[i, d] < floor): break
            u = A / C; full = A > C - max(inc[d], r)
            if not full and len(past):
                p = min(1., r * sharp * u / max(1 - u, 1e-9) if price is None else price(u, r))               # share of turbine-days allowed through at this balance
                if ev[i, d] < past[min(len(past) - 1, int((1 - p) * len(past)))]: break
            if works is not None and not works[i, d]: made += 1; A -= 1; back += 1 - abort; lost[i, d] = 1; continue
            out[i, d] = 1
            if mode == "ref": ref[i] = max(0., raw[i, d])
            if mode == "wait": wait[i] = rest if d - last[i] > 10**6 or d - last[i] > wait[i] + 60 else min(par, 2 * wait[i])
            last[i] = d; A -= 1; made += 1
        A += back; blocked[d] = A > C - max(inc[d], r); bal[d] = A
    return dict(tickets=out, balance=bal, income=inc, blocked=blocked, C=C, aborted=lost)

def _join(y, how):
    """Combine the sensors' departures y (n, sensors), missing = -inf."""
    z = np.sort(y, 1)[:, ::-1]; z = np.where(np.isfinite(z), z, np.nan)
    if how in ("max", "cusum"): return y.max(1)
    if how == "top2": return np.sort(y, 1)[:, -2:].mean(1)
    k = np.isfinite(z[:, :3 if how == "top3" else None]); return np.nansum(z[:, :k.shape[1]], 1) / np.maximum(k.sum(1), 1)

def _sensors(raw, service, beta, months, rest, memory, start, cap, access, crew, learn, works=None, abort=0., price=None, floor=None):
    """Same account and price with evidence per sensor, raw (n, sensors, days). learn = (how, H, k):
    how "max" / "top2": largest / mean of the two largest departures from the reference; "cusum": per-sensor sum of departures above k, restarted at a visit.
    "top3": mean of the three largest; "mean": mean over the sensors seen; a suffix "-named" moves only the reference of the sensor behind the visit.
    At a visit every sensor's level becomes its reference, fading with half-life H days. Also returns `why`: the sensor behind each inspection (-1 = none)."""
    how, H, k = learn; named = how.endswith("-named"); how = how.split("-")[0]; n, m, T = raw.shape; ref, S = np.zeros((n, m)), np.zeros((n, m)); ev = np.full((n, T), np.nan); why = np.full((n, T), -1, np.int16)
    C = cap or capacity(beta, n, months); A = C / 2; r = beta / 30.4375; out, lost = np.zeros((n, T), np.uint8), np.zeros((n, T), np.uint8); bal, inc, blocked = np.zeros(T), np.zeros(T), np.zeros(T, bool); last = np.full(n, -10**9)
    for d in range(start, T):
        ref *= .5 ** (1 / H); x = raw[:, :, d] - ref; seen = np.isfinite(x)
        if how == "cusum": S = np.where(seen, np.maximum(0, S + np.nan_to_num(x) - k), S); x = np.where(seen, S, np.nan)
        y = np.where(seen, x, -np.inf); has = seen.any(1); ev[:, d] = np.where(has, _join(y, how), np.nan); top = y.argmax(1)
        ev[~np.isfinite(ev[:, d]), d] = np.nan
        inc[d] = r * service[:, d].sum(); A = min(C, A + inc[d]); past = ev[:, max(start, d - memory):d]; past = np.sort(past[np.isfinite(past)])
        ok = np.isfinite(ev[:, d]) & service[:, d] & (d - last >= rest); made = 0; back = 0.
        if access is not None: ok &= access[:, d]
        for i in sorted(np.flatnonzero(ok), key=lambda j: -ev[j, d]):
            if A < 1 or (crew is not None and made >= crew) or (floor is not None and ev[i, d] < floor): break
            u = A / C
            if not A > C - max(inc[d], r) and len(past):
                p = min(1., r * u / max(1 - u, 1e-9) if price is None else price(u, r))
                if ev[i, d] < past[min(len(past) - 1, int((1 - p) * len(past)))]: break
            if works is not None and not works[i, d]: made += 1; A -= 1; back += 1 - abort; lost[i, d] = 1; continue
            up = seen[i] & ((np.arange(m) == top[i]) | (not named)); out[i, d] = 1; why[i, d] = top[i]; ref[i] = np.where(up, np.maximum(0, np.nan_to_num(raw[i, :, d])), ref[i]); S[i] = 0; last[i] = d; A -= 1; made += 1
        A += back; blocked[d] = A > C - max(inc[d], r); bal[d] = A
    return dict(tickets=out, balance=bal, income=inc, blocked=blocked, C=C, aborted=lost, why=why)
