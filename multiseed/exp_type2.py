"""
Type II headline experiments (type2_simulation.ipynb §8a–§8e), parameterised by seed.

Seed convention: seed=0 reproduces the notebook run exactly. For seed s, every
random source the notebook fixed (organism seed, trial seeds, start-point phase)
is shifted by s, so each seed is an independent organism + independent trials.
"""
import copy
import numpy as np
from mgcf_common import Environment, Type1Cells
from mgcf_type2 import (CFG2, Organism, cell_smell, cell_place, decide, run_org, transport,
                        teach_food, teach_danger, seek_trial, circle_points)

A_FOOD = np.array([65., 60.]); S0 = np.array([30., 30.])
TRIAL = 1000          # offset between seeds for per-trial RNGs


def _phase(seed, base=0.3):
    return base if seed == 0 else float(np.random.default_rng(10_000 + seed).uniform(0, 2 * np.pi))


# ---------------------------------------------------------------- 8a
def t2_parts_vs_whole(seed):
    """8a: cells are memoryless (diff = 0); the organism is not (diff > 0)."""
    cfg_det = dict(CFG2, noise=0.0)
    envA = Environment(cfg_det); envA.add_food(A_FOOD, amount=1e6)
    orgA = Organism(S0, cfg_det, seed=seed); teach_food(envA, orgA, A_FOOD)
    orgB = Organism(S0, cfg_det, seed=seed); orgB.x_o = orgA.x_o.copy(); orgB.xhat = orgA.xhat.copy()
    envA.blackout()
    rng = np.random.default_rng(5 + seed)
    cell_diff, org_diff = [], []
    for _ in range(200):
        xw = rng.uniform(10, 90, 2); xh = xw - S0
        uA = cell_smell(envA, xw + orgA.r, cfg_det); uB = cell_smell(envA, xw + orgB.r, cfg_det)
        aA = cell_place(xh, orgA.c, orgA.sigma_p); aB = cell_place(xh, orgB.c, orgB.sigma_p)
        cell_diff.append(max(np.abs(uA - uB).max(), np.abs(aA - aB).max()))
        tA, _ = decide(np.zeros(2), orgA.memory_readout(xh), 1.0, cfg_det, np.random.default_rng(0))
        tB, _ = decide(np.zeros(2), orgB.memory_readout(xh), 1.0, cfg_det, np.random.default_rng(0))
        org_diff.append(abs(np.angle(np.exp(1j * (tA - tB)))))
    org_deg = np.degrees(np.array(org_diff))
    return [dict(cond="cell", metric="max_output_diff", value=float(np.max(cell_diff))),
            dict(cond="organism", metric="mean_heading_diff_deg", value=float(org_deg.mean())),
            dict(cond="organism", metric="frac_points_diff_gt_1deg", value=float((org_deg > 1).mean()))]


# ---------------------------------------------------------------- 8b
def _exp1(cfg, A, S, group, seed, n=8, dist=35, T_sat=40, T_hun=100):
    env = Environment(cfg); env.add_food(A, amount=1e6)
    org = Organism(S, cfg, seed=seed); teach_food(env, org, A); env.blackout()
    if group == 'II_w0':
        org.w_food[:] = 0
    starts = np.clip(circle_points(A, dist, n, phase=_phase(seed)), 3, 96)
    succ, err, approach_sat = [], [], []
    for i, P in enumerate(starts):
        tseed = i + TRIAL * seed
        if group == 'I':
            cells = Type1Cells([P], dict(cfg, seed=tseed)); xs = []
            for _ in range(int((T_sat + T_hun) / cfg['dt'])):
                cells.step(env); xs.append(cells.X[0].copy())
            xs = np.array(xs); ns = int(T_sat / cfg['dt']); xsat, xhun = xs[:ns], xs[ns:]
        else:
            o = copy.deepcopy(org); o.rng = np.random.default_rng(tseed); transport(o, P)
            o.E = cfg['E_max']; o.alive = True
            o.h_clamp = 0.0; xsat = run_org(env, o, T_sat, step_env=False)['x']
            o.h_clamp = 1.0; xhun = run_org(env, o, T_hun, step_env=False)['x']
        d_sat = np.linalg.norm(xsat - A, axis=1); d_hun = np.linalg.norm(xhun - A, axis=1)
        settle = xhun[-int(30 / cfg['dt']):].mean(0)
        succ.append(d_hun.min() < 4); err.append(np.linalg.norm(settle - A))
        approach_sat.append(d_sat[0] - d_sat[-1])
    return float(np.mean(succ)), float(np.mean(err)), float(np.mean(approach_sat))


def t2_recall(seed):
    """8b: return to remembered food with no external signal (blackout)."""
    rows = []
    for g, lab in [('II', 'Type II'), ('II_w0', 'Type II, memory erased'), ('I', 'Type I')]:
        s, e, a = _exp1(CFG2, A_FOOD, S0, g, seed)
        rows += [dict(cond=lab, metric="success_rate", value=s),
                 dict(cond=lab, metric="memory_error", value=e),
                 dict(cond=lab, metric="approach_when_sated", value=a)]
    return rows


# ---------------------------------------------------------------- 8c
B = np.array([55., 50.]); RB = 8.0; S2 = np.array([20., 50.])


def _danger_setup(seed):
    env2 = Environment(CFG2); env2.add_danger(B, RB)
    org2 = Organism(S2, CFG2, seed=seed); teach_danger(env2, org2, B, B + np.array([20., 0.]))
    env2.add_food(B, amount=1e6); env2.warmup()
    phase = 0.5 * np.pi if seed == 0 else 0.5 * np.pi + float(np.random.default_rng(20_000 + seed).uniform(-0.15, 0.15))
    angs = np.linspace(phase, phase + np.pi, 12)
    starts2 = np.array([B + 22 * np.array([np.cos(a), np.sin(a)]) for a in angs])
    return env2, org2, starts2


def t2_conflict(seed):
    """8c: hunger vs learned danger; learned danger shifts the hunger threshold h*."""
    env2, org2, starts2 = _danger_setup(seed)
    hs = np.round(np.linspace(0, 1, 11), 2); rows = []
    for kp in [0, 5, 15, 30]:
        cfg = dict(org2.cfg, kappa=kp); P = []
        for h in hs:
            k_in = 0
            for i, St in enumerate(starts2):
                lg, _ = seek_trial(org2, env2, St, h=h, T=80, target=B, radius=RB, seed=i + TRIAL * seed, cfg=cfg)
                k_in += np.linalg.norm(lg['x'][-1] - B) < RB
            P.append(k_in / len(starts2))
            rows.append(dict(cond=f"kappa={kp}", metric=f"P_enter@h={h}", value=float(P[-1])))
        P = np.array(P); i = np.where(P >= 0.5)[0]
        rows.append(dict(cond=f"kappa={kp}", metric="h_star", value=float(hs[i[0]]) if len(i) else np.nan))
    c1 = dict(CFG2, seed=seed); cells = Type1Cells(starts2, c1); entered = np.zeros(len(starts2), bool)
    for _ in range(int(80 / c1['dt'])):
        cells.step(env2); entered |= np.linalg.norm(cells.X - B, axis=1) < RB
    rows.append(dict(cond="Type I", metric="P_enter", value=float(entered.mean())))
    return rows


def t2_extinction(seed):
    """8c (extinction): avoidance outlasts the threat; first-entry time scales with 1/lambda_w."""
    env2, org2, starts2 = _danger_setup(seed); rows = []
    for lam in [0.002, 0.004, 0.008]:
        times = []
        for i, P in enumerate(starts2[::3]):
            env_x = copy.deepcopy(env2); env_x.dangers[0]['active'] = False
            cfg_x = dict(CFG2, lambda_w=lam, kappa=15.0)
            lg, _ = seek_trial(org2, env_x, P, h=0.6, T=2000, target=B, radius=RB, seed=i + TRIAL * seed, cfg=cfg_x)
            times.append(lg['t'][-1] if np.linalg.norm(lg['x'][-1] - B) < RB else np.nan)
        times = np.array(times, float)
        rows += [dict(cond=f"lambda_w={lam}", metric="mean_first_entry", value=float(np.nanmean(times)) if np.isfinite(times).any() else np.nan),
                 dict(cond=f"lambda_w={lam}", metric="frac_entered", value=float(np.isfinite(times).mean())),
                 dict(cond=f"lambda_w={lam}", metric="mean_first_entry_times_lambda", value=float(np.nanmean(times) * lam) if np.isfinite(times).any() else np.nan)]
    return rows


# ---------------------------------------------------------------- 8d
A_H = np.array([60., 55.]); S_H = np.array([30., 30.])
DELTAS = np.array([0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2400, 3200])


def _tau50(succ):
    succ = np.array(succ); i = np.where(succ < 0.5)[0]
    if not len(i): return np.nan
    i = i[0]
    if i == 0: return 0.0
    x0, x1, y0, y1 = DELTAS[i - 1], DELTAS[i], succ[i - 1], succ[i]
    return float(x0 + (y0 - 0.5) * (x1 - x0) / (y0 - y1))


def _horizon_parts(seed, A_H=A_H):
    starts_h = circle_points(A_H, 20, 8, phase=0.0 if seed == 0 else _phase(seed))

    def trained_org(cfg):
        env = Environment(cfg); env.add_food(A_H, amount=1e6)
        o = Organism(S_H, cfg, seed=seed); teach_food(env, o, A_H); return o

    def success_II(org, env, lam, D, step_env=False):
        o = copy.deepcopy(org); o.cfg = dict(org.cfg, lambda_w=lam); o.w_food *= np.exp(-lam * D); s = 0
        for i, P in enumerate(starts_h):
            e = copy.deepcopy(env) if step_env else env
            o2 = copy.deepcopy(o); o2.rng = np.random.default_rng(i + TRIAL * seed); transport(o2, P); o2.h_clamp = 1.0
            lg = run_org(e, o2, 80, step_env=step_env, stop=lambda q: np.linalg.norm(q.x_o - A_H) < 4)
            s += np.linalg.norm(lg['x'][-1] - A_H) < 4
        return s / len(starts_h)

    def success_I(env):
        e = copy.deepcopy(env); cells = Type1Cells(starts_h, dict(e.cfg, seed=seed)); md = np.full(len(starts_h), 1e9)
        for _ in range(int(80 / e.cfg['dt'])):
            e.step(); cells.step(e); md = np.minimum(md, np.linalg.norm(cells.X - A_H, axis=1))
        return (md < 4).mean()

    return trained_org, success_II, success_I


def t2_horizon(seed):
    """8d: same delayed-search protocol; Type I horizon tracks 1/k, Type II horizon tracks 1/lambda_w."""
    trained_org, success_II, success_I = _horizon_parts(seed); rows = []
    for k in [0.005, 0.01, 0.02]:
        cfg_k = dict(CFG2, k=k, metab=0.0); org_k = trained_org(cfg_k)
        env_k = Environment(cfg_k); env_k.add_food(A_H, amount=1e6); env_k.warmup(max(1.5 / k, 100))
        for f in env_k.foods: f['on'] = False
        sI, sII, tprev = [], [], 0
        for D in DELTAS:
            for _ in range(int(round((D - tprev) / cfg_k['dt']))): env_k.step()
            tprev = D
            sI.append(success_I(env_k)); sII.append(success_II(org_k, env_k, 0.002, D, step_env=True))
        rows += [dict(cond=f"k={k}", metric="tau50_TypeI", value=_tau50(sI)),
                 dict(cond=f"k={k}", metric="tau50_TypeII", value=_tau50(sII))]
    org_l = trained_org(CFG2); env_l = Environment(CFG2); env_l.add_food(A_H, amount=1e6); env_l.blackout()
    for lam in [0.001, 0.002, 0.004, 0.008]:
        t = _tau50([success_II(org_l, env_l, lam, D) for D in DELTAS])
        rows += [dict(cond=f"lambda_w={lam}", metric="tau50_TypeII", value=t),
                 dict(cond=f"lambda_w={lam}", metric="tau50_times_lambda", value=t * lam)]
    return rows


A_CENTRE = np.array([50., 50.])


def _peak_offset(env, a):
    iy, ix = np.unravel_index(np.argmax(env.C), env.C.shape)
    return float(np.hypot(env.xx[iy, ix] - a[0], env.yy[iy, ix] - a[1]))


def t2_horizon_centred(seed):
    """8d control: is the k=0.005 dip caused by the arena walls?
    Same protocol as 8d, run (i) with the food where 8d puts it (60,55) and (ii) at the arena
    centre (50,50), where the reflecting walls cannot shift the odour peak. Records full success
    curves and the distance between the odour peak and the food."""
    rows = []
    for tag, a in [("orig", A_H), ("centre", A_CENTRE)]:
        trained_org, success_II, success_I = _horizon_parts(seed, a)
        for k in ([0.005, 0.01, 0.02] if tag == "centre" else [0.005]):
            cfg_k = dict(CFG2, k=k, metab=0.0); org_k = trained_org(cfg_k)
            env_k = Environment(cfg_k); env_k.add_food(a, amount=1e6); env_k.warmup(max(1.5 / k, 100))
            for f in env_k.foods: f['on'] = False
            sI, sII, tprev = [], [], 0
            for D in DELTAS:
                for _ in range(int(round((D - tprev) / cfg_k['dt']))): env_k.step()
                tprev = D
                sI.append(success_I(env_k)); sII.append(success_II(org_k, env_k, 0.002, D, step_env=True))
                if k == 0.005:
                    rows += [dict(cond=f"{tag} k={k}", metric=f"succII_D{D}", value=float(sII[-1])),
                             dict(cond=f"{tag} k={k}", metric=f"succI_D{D}", value=float(sI[-1])),
                             dict(cond=f"{tag} k={k}", metric=f"peak_offset_D{D}", value=_peak_offset(env_k, a))]
            rows += [dict(cond=f"{tag} k={k}", metric="tau50_TypeI", value=_tau50(sI)),
                     dict(cond=f"{tag} k={k}", metric="tau50_TypeII", value=_tau50(sII))]
    return rows


# ---------------------------------------------------------------- 8e
def t2_internal_rep(seed):
    """8e: with path-integration noise the organism goes where it *believes* the food is."""
    rows = []
    for sg in [0.0, 0.05, 0.1, 0.2, 0.4]:
        cfg_s = dict(CFG2, sigma_pi=sg)
        env_s = Environment(cfg_s); env_s.add_food(A_FOOD, amount=1e6)
        errs, belief = [], []
        for i in range(8):
            o = Organism(S0, cfg_s, seed=100 + i + TRIAL * seed); teach_food(env_s, o, A_FOOD)
            off0 = (o.xhat + S0) - o.x_o
            e2 = copy.deepcopy(env_s); e2.blackout()
            P = circle_points(A_FOOD, 30, 8, _phase(seed))[i]
            o.forced_target = P; run_org(e2, o, 30 / cfg_s['v0'] + 2, step_env=False); o.forced_target = None
            o.h_clamp = 1.0; lg = run_org(e2, o, 120, step_env=False)
            settle = lg['x'][-150:].mean(0); off1 = (lg['xhat'][-1] + S0) - lg['x'][-1]
            errs.append(np.linalg.norm(settle - A_FOOD)); belief.append(np.linalg.norm(off1 - off0))
        errs, belief = np.array(errs), np.array(belief)
        r = float(np.corrcoef(errs, belief)[0, 1]) if sg > 0 and errs.std() > 0 and belief.std() > 0 else np.nan
        rows += [dict(cond=f"sigma_pi={sg}", metric="memory_error", value=float(errs.mean())),
                 dict(cond=f"sigma_pi={sg}", metric="belief_drift", value=float(belief.mean())),
                 dict(cond=f"sigma_pi={sg}", metric="corr_error_vs_drift", value=r)]
    return rows


EXPERIMENTS = {
    "T2_8a_parts_vs_whole": t2_parts_vs_whole,
    "T2_8b_recall": t2_recall,
    "T2_8c_conflict": t2_conflict,
    "T2_8c_extinction": t2_extinction,
    "T2_8d_horizon": t2_horizon,
    "T2_8d_centred": t2_horizon_centred,
    "T2_8e_internal_rep": t2_internal_rep,
}
