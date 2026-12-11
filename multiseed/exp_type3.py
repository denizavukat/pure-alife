"""
Type III headline experiments (type3_n30_simulation_2.ipynb §10, D1–D6), N = 30, parameterised by seed.

Seed convention: seed=0 uses the notebook's seeds (society seed 2/3/4/5/6, tutor 11, ...);
seed s shifts each of them by s. SocialAgent ids are reset at the start of every run so
results do not depend on what ran before in the same process. (The notebook did not reset
them, so D5 at seed=0 can differ slightly from the notebook's saved numbers.)
"""
import copy
import numpy as np
from mgcf_common import Environment
from mgcf_type2 import CFG2, Organism, transport, teach_danger
from mgcf_type3 import CFG3, Society, SocialAgent, kendall_tau, landau_h

N_AGENTS = 30
# Match type3_n30_simulation_2.ipynb exactly. mgcf_type3.py was edited after that notebook
# was run (enc_r 8 -> 30, perc_r 15 -> 35), so these are set explicitly here.
CFG3.update(N=N_AGENTS, enc_r=8.0, perc_r=15.0)
NEST = np.array(CFG3['nest'])
BZ, RBZ = np.array([70., 50.]), 8.0
TRIAL = 1000


def _reset_ids():
    SocialAgent._next_id = 0


def demo_world():
    env = Environment(CFG2)
    for p in [(25, 30), (75, 28), (72, 75), (28, 72)]: env.add_food(p, amount=1e6)
    env.warmup(); return env


def abundance_world():
    env = Environment(CFG2)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        env.add_food(50 + 25 * np.array([np.cos(a), np.sin(a)]), amount=1e6)
    env.warmup(); return env


def zone_world():
    env = Environment(CFG2); env.add_food(BZ, amount=1e6)
    for p in [(25, 30), (28, 72)]: env.add_food(p, amount=1e6)
    env.warmup(); return env


# ---------------------------------------------------------------- D1
def t3_D1_dependence(seed):
    """D1: socially learned goal survives the group's absence (Type II); a norm does not (Type III)."""
    _reset_ids()
    F = np.array([30., 70.])
    env_sl = Environment(CFG2); env_sl.add_food(F, amount=1e6)
    tutor = Organism(NEST, CFG2, seed=11 + seed * 100)
    novice = Organism(NEST + [2, 0], CFG2, seed=12 + seed * 100); novice.xhat = np.array([2., 0.])
    tutor.forced_target = F
    for _ in range(int(80 / CFG2['dt'])):
        tutor.step(env_sl); novice.forced_target = tutor.x_o.copy(); novice.step(env_sl)
    tutor.forced_target = novice.forced_target = None
    env_sl.blackout()

    def sl_test(with_tutor):
        ok = 0
        starts = [NEST + 20 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        for k, P in enumerate(starts):
            o = copy.deepcopy(novice); o.rng = np.random.default_rng(k + TRIAL * seed)
            transport(o, np.clip(P, 3, 96)); o.h_clamp = 1.0
            tt = copy.deepcopy(tutor); tt.h_clamp = 1.0
            for _ in range(int(120 / CFG2['dt'])):
                o.step(env_sl)
                if with_tutor: tt.step(env_sl)
                if np.linalg.norm(o.x_o - F) < 4: ok += 1; break
        return ok / len(starts)

    sl_with, sl_alone = sl_test(True), sl_test(False)

    env_n = zone_world()
    soc_n = Society(env_n, cfg3=dict(mode='prestige'), seed=5 + seed, zone=(BZ, RBZ))
    for a in soc_n.agents: a.n = 1.0
    soc_n.run(200)
    newbie = soc_n._new_agent(1, 999 + seed); soc_n.agents[0] = newbie
    soc_n.D[0, :] = soc_n.D[:, 0] = 0; soc_n.P[0, :] = soc_n.P[:, 0] = 0
    soc_n.last_meet[0, :] = soc_n.last_meet[:, 0] = -1e9
    soc_n.run(250)
    newbie_n = float(soc_n.agents[0].n); newbie_wd = float(soc_n.agents[0].org.w_danger.max())

    def norm_test(group_present, trials=12, T=60):
        entered = 0
        for k, ang in enumerate(np.linspace(0.6 * np.pi, 1.4 * np.pi, trials)):
            s = copy.deepcopy(soc_n); s.rng = np.random.default_rng(k + TRIAL * seed)
            me = s.agents[0]; me.org.rng = np.random.default_rng(100 + k + TRIAL * seed)
            P = BZ + (RBZ + 4) * np.array([np.cos(ang), np.sin(ang)])
            transport(me.org, P); me.org.h_clamp = 0.7; me.org.E = CFG2['E_max']
            for j, b in enumerate(s.agents[1:], start=1):
                if group_present:
                    spot = P + 7 * np.array([np.cos(ang + 0.6 * j), np.sin(ang + 0.6 * j)]) * np.sign(np.cos(ang)) * -1
                    transport(b.org, np.clip(spot, 3, 96)); b.org.forced_target = b.org.x_o.copy()
                else:
                    s.absent.add(j); transport(b.org, np.array([5., 5.]))
            for _ in range(int(T / CFG2['dt'])):
                s.step()
                if s.in_zone(me.org.x_o): entered += 1; break
        return entered / trials

    n_with, n_alone = norm_test(True), norm_test(False)
    return [dict(cond="(a) social learning (Type II)", metric="goal_kept_group_present", value=sl_with),
            dict(cond="(a) social learning (Type II)", metric="goal_kept_group_absent", value=sl_alone),
            dict(cond="(b) norm (Type III)", metric="goal_kept_group_present", value=1 - n_with),
            dict(cond="(b) norm (Type III)", metric="goal_kept_group_absent", value=1 - n_alone),
            dict(cond="(b) norm (Type III)", metric="newbie_norm_n", value=newbie_n),
            dict(cond="(b) norm (Type III)", metric="newbie_w_danger_max", value=newbie_wd)]


# ---------------------------------------------------------------- D2
def t3_D2_abundance(seed):
    """D2: with all biological needs met, social gradients keep being generated (G+ > 0)."""
    rows = []
    for mode in ['dominance', 'prestige', 'combined', 'off']:
        _reset_ids()
        soc = Society(abundance_world(), cfg3=dict(mode=mode), seed=2 + seed)
        for a in soc.agents: a.org.h_clamp = 0.0
        Gp, V = [], []
        for _ in range(20):
            soc.run(50)
            Gp.append(np.mean([max(a.G, 0) for a in soc.agents])); V.append(np.var(soc.status()))
        rows += [dict(cond=mode, metric="G_plus_late", value=float(np.mean(Gp[10:]))),
                 dict(cond=mode, metric="status_var_late", value=float(np.mean(V[10:])))]
    return rows


# ---------------------------------------------------------------- D3
def t3_D3_colony_signal(seed):
    """D3: sated workers keep foraging in proportion to the colony store deficit."""
    rows = []
    for kcol, label in [(CFG3['kappa_col'], 'proto-Type III (store signal)'), (0.0, 'Type II (no signal)')]:
        dels = []
        for dfc in [0.0, 0.25, 0.5, 0.75, 1.0]:
            _reset_ids()
            soc = Society(demo_world(), cfg3=dict(mode='off', kappa_col=kcol), seed=4 + seed)
            soc.store_clamp = soc.store_target * (1 - dfc)
            for a in soc.agents: a.org.h_clamp = 0.0
            soc.run(600)
            d = sum(a.deliveries for a in soc.agents) / len(soc.agents) / 6
            dels.append(d)
            rows.append(dict(cond=label, metric=f"deliveries_per_agent_100t@deficit={dfc}", value=float(d)))
        rows.append(dict(cond=label, metric="slope_deliveries_vs_deficit",
                         value=float(np.polyfit([0, .25, .5, .75, 1], dels, 1)[0])))
    return rows


# ---------------------------------------------------------------- D4
def _run_d4(conform, seed, mode='combined', kappa_s=None, T=2400, life=400):
    _reset_ids()
    env = zone_world(); env.add_danger(BZ, RBZ)
    c3 = dict(mode=mode, conform=conform, lifespan=life)
    if kappa_s is not None: c3['kappa_s'] = kappa_s
    soc = Society(env, cfg3=c3, seed=seed, zone=(BZ, RBZ))
    for a in soc.agents:
        start = a.org.x_o.copy()
        teach_danger(env, a.org, BZ, BZ + np.array([15., 0.]))
        transport(a.org, start); a.org.E = CFG2['E_max']; a.org.alive = True; a.n = 1.0
    env.dangers[0]['active'] = False
    founders = {a.id for a in soc.agents}
    inside, nmean, fshare, tt = [], [], [], []
    for _ in range(int(T / 100)):
        cnt = tot = 0
        for _ in range(int(100 / CFG2['dt'])):
            soc.step(); tot += len(soc.agents); cnt += sum(soc.in_zone(a.org.x_o) for a in soc.agents)
        inside.append(cnt / tot); nmean.append(np.mean([a.n for a in soc.agents]))
        fshare.append(np.mean([a.id in founders for a in soc.agents])); tt.append(soc.t)
    return np.array(tt), np.array(inside), np.array(nmean), np.array(fshare)


D4_CONDS = [('Type II (personal memory only)', dict(conform=0.0, mode='off', kappa_s=0.0)),
            ('Type III, conformity c=0.05', dict(conform=0.05)),
            ('Type III, conformity c=0.3', dict(conform=0.3)),
            ('Type III, conformity c=0.6', dict(conform=0.6))]


def t3_D4_norm_generations(seed):
    """D4: the avoidance norm outlives every individual who experienced the danger."""
    rows = []
    for label, kw in D4_CONDS:
        t, inside, n, fsh = _run_d4(seed=3 + seed, **kw)
        gone = np.where(fsh == 0)[0]
        last_founder = t[gone[0]] if len(gone) else np.nan
        m = t > last_founder if len(gone) else np.zeros_like(t, bool)
        rows += [dict(cond=label, metric="time_in_zone_after_founders", value=float(inside[m].mean()) if m.any() else np.nan),
                 dict(cond=label, metric="time_in_zone_400_1200", value=float(inside[(t > 400) & (t <= 1200)].mean())),
                 dict(cond=label, metric="time_in_zone_1200_2400", value=float(inside[t > 1200].mean())),
                 dict(cond=label, metric="final_norm_n", value=float(n[-1])),
                 dict(cond=label, metric="t_last_founder_died", value=float(last_founder))]
    return rows


# ---------------------------------------------------------------- D5
def t3_D5_where_hierarchy(seed, reps=6):
    """D5: removing agents keeps the rank order; erasing relations (all agents present) destroys it."""
    rows = []
    for mode in ['dominance', 'prestige', 'combined']:
        _reset_ids()
        base = Society(demo_world(), cfg3=dict(mode=mode), seed=6 + seed); base.run(1000)
        s0 = base.status().copy()
        for arm in ['control', 'remove 3 agents', 'erase relations']:
            taus = []
            for rep in range(reps):
                r = rep + TRIAL * seed
                s = copy.deepcopy(base); s.rng = np.random.default_rng(r)
                for a in s.agents: a.org.rng = np.random.default_rng(r * 100 + a.id)
                keep = list(range(len(s.agents)))
                if arm.startswith('remove'):
                    gone = list(np.random.default_rng(r).choice(len(s.agents), 3, replace=False))
                    s.absent = set(gone); keep = [i for i in keep if i not in gone]
                    for i in gone: transport(s.agents[i].org, np.array([3., 3.]))
                if arm.startswith('erase'):
                    s.D[:] = 0; s.P[:] = 0; s.last_meet[:] = -1e9
                s.run(150)
                taus.append(kendall_tau(s0[keep], s.status()[keep]))
            rows.append(dict(cond=f"{mode} | {arm}", metric="kendall_tau", value=float(np.mean(taus))))
    return rows


# ---------------------------------------------------------------- D6
def t3_D6_needs_typeII(seed):
    """D6: social gradients need Type II capacities (path integration, social memory)."""
    rows = []
    for label, pi, sm in [('Full Type II agents', False, False), ('No path integration', True, False),
                          ('No social memory', False, True), ('Neither', True, True)]:
        _reset_ids()
        soc = Society(abundance_world(), cfg3=dict(mode='combined'), seed=2 + seed)
        for a in soc.agents: a.org.h_clamp = 0.0; a.no_pi = pi; a.no_social_memory = sm
        Gp, Dm = [], []
        for _ in range(20):
            soc.run(50); Gp.append(np.mean([max(a.G, 0) for a in soc.agents]))
            Dm.append(np.mean([a.drive_mag for a in soc.agents]))
        rows += [dict(cond=label, metric="deliveries_total", value=float(sum(a.deliveries for a in soc.agents))),
                 dict(cond=label, metric="G_plus", value=float(np.mean(Gp[5:]))),
                 dict(cond=label, metric="social_drive", value=float(np.mean(Dm[5:]))),
                 dict(cond=label, metric="landau_h_final", value=float(landau_h(soc.D + soc.P)))]
    return rows


EXPERIMENTS = {
    "T3_D1_dependence": t3_D1_dependence,
    "T3_D2_abundance": t3_D2_abundance,
    "T3_D3_colony_signal": t3_D3_colony_signal,
    "T3_D4_norm_generations": t3_D4_norm_generations,
    "T3_D5_where_hierarchy": t3_D5_where_hierarchy,
    "T3_D6_needs_typeII": t3_D6_needs_typeII,
}
