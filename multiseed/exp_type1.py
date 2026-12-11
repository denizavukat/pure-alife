"""
Type I headline experiments (type1_simulation.ipynb §5c, §5d), parameterised by seed.

Seed convention: seed=0 reproduces the notebook run exactly.
Dynamics come from mgcf_common (identical update rule to the notebook's own copy).
"""
import copy
import numpy as np
from mgcf_common import DEFAULT_CFG, Environment, gradient_at, Type1Cells, ring_positions


def _run(env, cells, T, target=None, events=None):
    """Copy of the notebook's run() (cell 12), without field recording."""
    c = cells.cfg
    events = dict(events or {})
    log = dict(t=[], X=[], A=[], sensed=[], danger=[])
    for s in range(int(T / c['dt'])):
        t_rel = s * c['dt']
        for te in list(events):
            if t_rel >= te:
                events.pop(te)(env)
        env.step()
        info = cells.step(env)
        log['t'].append(t_rel); log['X'].append(cells.X.copy())
        log['sensed'].append(info['sensed']); log['danger'].append(info['danger'])
        if target is not None:
            d = np.asarray(target) - cells.X
            log['A'].append(np.cos(info['theta'] - np.arctan2(d[:, 1], d[:, 0])))
    return {k: np.array(v) for k, v in log.items()}


def _kill_sources(env):
    for f in env.foods:
        f['on'] = False


def _measure_tau(log, t0, frac=0.5):
    s = log['sensed'].mean(1)
    idx = np.where((log['t'] > t0) & (s < frac))[0]
    return float(log['t'][idx[0]] - t0) if len(idx) else np.nan


def _exp_cut(k, t0=20, n=40, seed=0, v0=0.05, R=(10, 16)):
    c = copy.deepcopy(DEFAULT_CFG); c.update(k=k, seed=seed, v0=v0, noise=0.2)
    env = Environment(c); env.add_food([50, 50], amount=1e6); env.warmup(max(1.5 / k, 100))
    cells = Type1Cells(ring_positions(n, [50, 50], *R, np.random.default_rng(seed)), c)
    g0 = np.median(np.linalg.norm(gradient_at(env, cells.X), axis=1))
    log = _run(env, cells, T=t0 + 8 / k, target=[50, 50], events={t0: _kill_sources})
    return _measure_tau(log, t0), float(np.log(g0 / c['g_th']) / k)


def t1_horizon(seed):
    """5c: Type I horizon tau scales with signal lifetime 1/k."""
    ks = [0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
    rows, taus = [], []
    for k in ks:
        tau, bound = _exp_cut(k, seed=seed)
        taus.append(tau)
        rows += [dict(cond=f"k={k}", metric="tau", value=tau),
                 dict(cond=f"k={k}", metric="tau_upper_bound", value=bound),
                 dict(cond=f"k={k}", metric="tau_times_k", value=tau * k)]
    inv, taus = 1 / np.array(ks), np.array(taus)
    ok = ~np.isnan(taus)
    slope, icpt = np.polyfit(inv[ok], taus[ok], 1)
    rows += [dict(cond="fit", metric="slope_tau_vs_1/k", value=float(slope)),
             dict(cond="fit", metric="intercept", value=float(icpt)),
             dict(cond="fit", metric="pearson_r", value=float(np.corrcoef(inv[ok], taus[ok])[0, 1]))]
    return rows


def t1_satiety(seed):
    """5d: satiety (E0) does not change Type I behaviour towards food inside a danger zone."""
    rows = []
    for E0 in [0.3, 0.6, 1.0, 1.5, 2.0]:
        c = copy.deepcopy(DEFAULT_CFG); c.update(E0=E0, metab=0.001, seed=seed)
        env = Environment(c); env.add_food([50, 50], amount=1e6); env.add_danger([50, 50], 8)
        env.warmup()
        cells = Type1Cells(ring_positions(40, [50, 50], 20, 30, np.random.default_rng(2 + seed)), c)
        lg = _run(env, cells, T=200)
        rows += [dict(cond=f"E0={E0}", metric="p_enter_danger", value=float(lg['danger'].any(0).mean())),
                 dict(cond=f"E0={E0}", metric="p_dead", value=float((~cells.alive).mean()))]
    return rows


EXPERIMENTS = {
    "T1_5c_horizon": t1_horizon,
    "T1_5d_satiety": t1_satiety,
}
