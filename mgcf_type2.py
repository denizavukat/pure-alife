"""
mgcf_type2.py — Type II organizma (notebook 2'deki kodun aynısı).

Notebook 2 (type2_simulation.ipynb) §2–§6'daki kod hücrelerinden değiştirilmeden alınmıştır.
Tek ek: Organism.extra_drive kancası. None olduğunda (varsayılan) organizmanın davranışı
notebook 2 ile birebir aynıdır. Type III, sosyal terimi bu kancadan ekler.
"""
import copy
import numpy as np
from mgcf_common import (DEFAULT_CFG, Environment, gradient_at, type1_policy,
                         Type1Cells, reflect, make_cfg)

CFG2 = make_cfg(
    k=0.005, metab=0.002, danger_rate=0.05, E0=2.0, noise=0.15,
    n_side=5, body_spacing=1.0, R=45.0, sigma_p_factor=0.6,
    eta_f=0.5, eta_d=0.5, lambda_w=0.001, eta_c=0.05, lambda_c=0.001, m_th=1e-3,
    alpha=1.0, gamma=20.0, kappa=15.0, eps=1.0, E_max=2.0,
    sigma_pi=0.0,
)

def body_layout(cfg):
    # Hücrelerin iki sabit özelliği: gövdedeki yer r_i ve tercih bölgesi c_i (topografik eşleme)
    n = cfg['n_side']
    idx = np.arange(n) - (n - 1) / 2
    gy, gx = np.meshgrid(idx, idx, indexing='ij')          # satır = y, sütun = x
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    r = grid * cfg['body_spacing']                          # gövdedeki yer
    spacing = 2 * cfg['R'] / (n - 1)
    c = grid * spacing                                      # tercih bölgesi (organizmanın kendi koordinatı)
    sigma_p = cfg['sigma_p_factor'] * spacing
    return r, c, sigma_p


# ---------- HÜCRE KURALLARI: saf fonksiyonlar, durum tutmazlar ----------
def cell_smell(env, positions, cfg):
    # Type I: kendi noktasındaki yerel gradyanın yönü (eşiğin altındaysa 0)
    g = gradient_at(env, positions)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return np.where(n >= cfg['g_th'], g / np.maximum(n, 1e-12), 0.0)

def cell_place(xhat, centers, sigma_p):
    # Konum tepkisi: organizma kendini bu hücrenin bölgesine yakın sanıyorsa aktif
    d2 = np.sum((centers - xhat)**2, axis=1)
    return np.exp(-d2 / (2 * sigma_p**2))

def cell_place_grad(xhat, centers, sigma_p, a):
    # d a_i / d xhat  (karar kuralındaki harita gradyanı için)
    return a[:, None] * (centers - xhat) / sigma_p**2

def decide(u_ext, mem, h, cfg, rng):
    # Motor kararı. Girdiler: koklama ortalaması, bellek okuması, açlık. x_o YOK, L YOK.
    gf, gd = mem['gM_food'], mem['gM_danger']
    if np.linalg.norm(gf) < cfg['m_th']: gf = np.zeros(2)       # okunamayacak kadar zayıf bellek
    if np.linalg.norm(gd) < cfg['m_th']: gd = np.zeros(2)
    z = rng.uniform(0, 2*np.pi); zeta = np.array([np.cos(z), np.sin(z)])
    d = h * (cfg['alpha'] * u_ext + cfg['gamma'] * gf) - cfg['kappa'] * gd + (1 - h) * cfg['eps'] * zeta
    if np.linalg.norm(d) < 1e-9:
        return rng.uniform(0, 2*np.pi), d
    return np.arctan2(d[1], d[0]) + cfg['noise'] * rng.standard_normal(), d

class Organism:
    def __init__(self, x_world, cfg, seed=0):
        self.cfg = cfg
        self.r, self.c, self.sigma_p = body_layout(cfg)
        self.n = len(self.r)
        # --- dünya fiziği (karar bunu OKUMAZ) ---
        self.x_o = np.array(x_world, float)
        # --- organizmanın iç durumu ---
        self.xhat = np.zeros(2)                  # kendi koordinatında başlangıç (0,0)
        self.E = cfg['E0']
        self.w_food = np.zeros(self.n)
        self.w_danger = np.zeros(self.n)
        self.W_cc = np.zeros((self.n, self.n))
        # --- deneyci denetimleri ---
        self.enabled = np.ones(self.n, bool)
        self.h_clamp = None
        self.forced_target = None
        self.extra_drive = None       # Type III kancası: None ise davranış notebook 2 ile birebir aynı
        self.alive = True
        self.rng = np.random.default_rng(seed)

    def hunger(self):
        if self.h_clamp is not None:
            return self.h_clamp
        return float(np.clip(1 - self.E / self.cfg['E_max'], 0, 1))

    def place_activity(self, xhat=None):
        xhat = self.xhat if xhat is None else xhat
        return cell_place(xhat, self.c, self.sigma_p) * self.enabled

    def memory_readout(self, xhat=None):
        # 25 hücrenin ortak çıktısı: M ve gradyanı
        xhat = self.xhat if xhat is None else xhat
        a = self.place_activity(xhat)
        ga = cell_place_grad(xhat, self.c, self.sigma_p, a)
        return dict(a=a, M_food=self.w_food @ a, M_danger=self.w_danger @ a,
                    gM_food=self.w_food @ ga, gM_danger=self.w_danger @ ga)

    def step(self, env):
        c = self.cfg
        if not self.alive:
            return dict(theta=np.nan, I_eat=0.0, I_harm=0.0, h=self.hunger(), u_ext=np.zeros(2))
        # 1) 25 hücre koklar (dünyadaki fiziksel yerlerinde)
        u = cell_smell(env, self.x_o + self.r, c) * self.enabled[:, None]
        u_ext = u.sum(0) / max(self.enabled.sum(), 1)
        # 2) 25 hücre konum tepkisi verir, harita okunur
        mem = self.memory_readout()
        h = self.hunger()
        # 3) karar
        if self.forced_target is not None:                       # deneyci yönlendirmesi
            dv = np.asarray(self.forced_target) - self.x_o
            theta = np.arctan2(dv[1], dv[0]) if np.linalg.norm(dv) > 0.5 else self.rng.uniform(0, 2*np.pi)
        else:
            theta, d = decide(u_ext, mem, h, c, self.rng)
            if self.extra_drive is not None:                    # Type III: sosyal terim (yoksa Type II'nin aynısı)
                extra = self.extra_drive(self, u_ext, mem, h)
                d2 = d + extra
                if np.linalg.norm(extra) > 1e-12 and np.linalg.norm(d2) > 1e-9:
                    theta = np.arctan2(d2[1], d2[0]) + c['noise'] * self.rng.standard_normal()
        # 4) hareket (fizik)
        step = c['v0'] * c['dt'] * np.array([np.cos(theta), np.sin(theta)])
        new = reflect(self.x_o + step, c['L'])
        moved = new - self.x_o
        self.x_o = new
        # 5) yol entegrasyonu: yalnızca kendi hareketi (+ hata)
        self.xhat = self.xhat + moved + c['sigma_pi'] * np.sqrt(c['dt']) * self.rng.standard_normal(2)
        # 6) temas: yeme ve hasar
        bite = 0.0
        for f in env.foods:
            if f['on'] and f['amount'] > 0 and np.linalg.norm(self.x_o - f['pos']) < c['eat_radius']:
                b = min(c['eat_rate'] * c['dt'], f['amount']); f['amount'] -= b; bite += b
        I_eat = bite / c['dt']
        I_harm = float(env.in_danger(self.x_o)[0])
        # 7) enerji
        self.E = min(self.E - c['metab'] * c['dt'] + bite - c['danger_rate'] * c['dt'] * I_harm, c['E_max'])
        if self.E <= 0:
            self.alive = False
        # 8) öğrenme (yerel Hebbian), yeni konum tahminiyle
        a = self.place_activity(); dt = c['dt']
        self.w_food   += dt * (c['eta_f'] * a * I_eat  * (1 - self.w_food)   - c['lambda_w'] * self.w_food)
        self.w_danger += dt * (c['eta_d'] * a * I_harm * (1 - self.w_danger) - c['lambda_w'] * self.w_danger)
        self.W_cc     += dt * (c['eta_c'] * np.outer(a, a) - c['lambda_c'] * self.W_cc)
        np.fill_diagonal(self.W_cc, 0)
        return dict(theta=theta, I_eat=I_eat, I_harm=I_harm, h=h, u_ext=u_ext)

def run_org(env, org, T, step_env=True, record_every=0, stop=None):
    c = org.cfg
    log = dict(t=[], x=[], xhat=[], h=[], E=[], eat=[], harm=[], u=[], frames=[])
    for s in range(int(round(T / c['dt']))):
        if step_env:
            env.step()
        info = org.step(env)
        log['t'].append(s * c['dt']); log['x'].append(org.x_o.copy()); log['xhat'].append(org.xhat.copy())
        log['h'].append(info['h']); log['E'].append(org.E); log['eat'].append(info['I_eat'])
        log['harm'].append(info['I_harm']); log['u'].append(np.linalg.norm(info['u_ext']))
        if record_every and s % record_every == 0:
            log['frames'].append(dict(C=env.C.copy(), wf=org.w_food.copy(), wd=org.w_danger.copy(),
                                      x=org.x_o.copy(), xhat=org.xhat.copy(), h=info['h'],
                                      a=org.place_activity()))
        if stop is not None and stop(org):
            break
    for k_ in ['t', 'x', 'xhat', 'h', 'E', 'eat', 'harm', 'u']:
        log[k_] = np.array(log[k_])
    return log


def run_phases(env, org, phases, record_every=0):
    # phases: [dict(name, T, h=None, target=None, before=callable(env, org), step_env=True), ...]
    logs, bounds, t0 = [], [], 0.0
    for ph in phases:
        if ph.get('before'): ph['before'](env, org)
        org.h_clamp = ph.get('h', None)
        org.forced_target = ph.get('target', None)
        lg = run_org(env, org, ph['T'], step_env=ph.get('step_env', True), record_every=record_every)
        lg['t'] = lg['t'] + t0
        for f in lg['frames']: f['phase'] = ph['name']
        logs.append(lg); bounds.append((t0, ph['name'])); t0 = lg['t'][-1] + org.cfg['dt']
    org.h_clamp = None; org.forced_target = None
    out = {k_: np.concatenate([l[k_] for l in logs]) for k_ in ['t', 'x', 'xhat', 'h', 'E', 'eat', 'harm', 'u']}
    out['frames'] = sum([l['frames'] for l in logs], [])
    out['bounds'] = bounds
    return out


def transport(org, new_world):
    new_world = np.asarray(new_world, float)
    org.xhat = org.xhat + (new_world - org.x_o)      # organizma taşındığını hisseder
    org.x_o = new_world.copy()


def teach_food(env, org, food_pos, T_eat=25):
    org.forced_target = np.asarray(food_pos)
    run_org(env, org, T=np.linalg.norm(np.asarray(food_pos) - org.x_o) / org.cfg['v0'] + T_eat, step_env=False)
    org.forced_target = None


def teach_danger(env, org, center, exit_point):
    for tgt in [center, exit_point]:
        org.forced_target = np.asarray(tgt)
        run_org(env, org, T=np.linalg.norm(np.asarray(tgt) - org.x_o) / org.cfg['v0'] + 2, step_env=False)
    org.forced_target = None


def seek_trial(org, env, start_world, h=1.0, T=100, target=None, radius=4.0, seed=0, cfg=None):
    # Organizmanın kopyasını start_world'e taşı, açlığı sabitle, çalıştır.
    o = copy.deepcopy(org); o.rng = np.random.default_rng(seed); o.E = o.cfg['E_max']; o.alive = True   # deneyci testten önce besler
    if cfg is not None: o.cfg = cfg
    transport(o, start_world); o.h_clamp = h
    stop = (lambda q: np.linalg.norm(q.x_o - target) < radius) if target is not None else None
    return run_org(env, o, T, step_env=False, stop=stop), o


def circle_points(center, radius, n, phase=0.0):
    a = phase + 2*np.pi*np.arange(n)/n
    return np.asarray(center) + radius*np.stack([np.cos(a), np.sin(a)], 1)
