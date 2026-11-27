"""
mgcf_common.py — Type I ve Type II notebook'larının ortak dünyası.

İçerik:
  - DEFAULT_CFG        : çevre ve Type I parametreleri
  - Environment        : koku alanı  dC/dt = D lap C - k C + S
  - bilinear, gradient_at : alanı sürekli konumlarda okuma
  - type1_policy       : Type I karar kuralı  theta = f(g) + gürültü
  - Type1Cells         : bağımsız Type I hücreler (karşılaştırma için)
  - ring_positions     : yardımcı

Type I notebook'una göre iki düzeltme içerir:
  1) Yemek yalnızca kaynak açıkken yenebilir.
  2) Hizalanma, hareketten ÖNCEKİ konuma göre hesaplanır (run_type1).
"""
import copy
import numpy as np

DEFAULT_CFG = dict(
    L=100, D=1.0, k=0.005, dt=0.2,
    src_strength=1.0, src_sigma=2.0,
    v0=0.5, g_th=1e-4, noise=0.3,
    metab=0.01, eat_rate=0.2, eat_radius=3.0, danger_rate=0.5,
    E0=1.0, seed=0,
)


class Environment:
    """Dünya: koku ızgarası + yemekler + tehlike bölgeleri. Canlı değildir, hafızası yoktur."""

    def __init__(self, cfg):
        self.cfg = cfg
        L = cfg['L']
        self.C = np.zeros((L, L))
        yy, xx = np.mgrid[0:L, 0:L]
        self.xx, self.yy = xx.astype(float), yy.astype(float)
        self.foods, self.dangers = [], []
        self.t = 0.0
        self._grad = None

    def add_food(self, pos, amount=50.0, on=True):
        self.foods.append(dict(pos=np.array(pos, float), amount=amount, on=on))

    def add_danger(self, center, radius, active=True):
        self.dangers.append(dict(center=np.array(center, float), radius=radius, active=active))

    def source_field(self):
        c = self.cfg
        S = np.zeros_like(self.C)
        for f in self.foods:
            if f['on'] and f['amount'] > 0:
                d2 = (self.xx - f['pos'][0])**2 + (self.yy - f['pos'][1])**2
                S += c['src_strength'] * np.exp(-d2 / (2 * c['src_sigma']**2))
        return S

    def laplacian(self):
        P = np.pad(self.C, 1, mode='edge')
        return P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2] - 4 * self.C

    def step(self):
        c = self.cfg
        self.C += c['dt'] * (c['D'] * self.laplacian() - c['k'] * self.C + self.source_field())
        np.maximum(self.C, 0, out=self.C)
        self.t += c['dt']
        self._grad = None

    def warmup(self, T=None):
        T = T if T is not None else 1.5 / self.cfg['k']
        for _ in range(int(T / self.cfg['dt'])):
            self.step()

    def blackout(self):
        """Karartma: yemekler kapanır ve koku anında sıfırlanır. Dünya artık hiçbir bilgi taşımaz."""
        for f in self.foods:
            f['on'] = False
        self.C[:] = 0
        self._grad = None

    def grad(self):
        if self._grad is None:
            gy, gx = np.gradient(self.C)
            self._grad = (gx, gy)
        return self._grad

    def in_danger(self, X):
        X = np.atleast_2d(X)
        m = np.zeros(len(X), bool)
        for d in self.dangers:
            if d['active']:
                m |= np.linalg.norm(X - d['center'], axis=1) < d['radius']
        return m


def bilinear(F, X):
    L = F.shape[0]
    x = np.clip(X[:, 0], 0, L - 1.001)
    y = np.clip(X[:, 1], 0, L - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    u, w = x - x0, y - y0
    return ((1-u)*(1-w)*F[y0, x0] + u*(1-w)*F[y0, x0+1]
            + (1-u)*w*F[y0+1, x0] + u*w*F[y0+1, x0+1])


def gradient_at(env, X):
    gx, gy = env.grad()
    X = np.atleast_2d(X)
    return np.stack([bilinear(gx, X), bilinear(gy, X)], axis=1)


def type1_policy(g, rng, cfg):
    """Type I: yön yalnızca anlık yerel gradyanın fonksiyonu (+ gürültü)."""
    n = len(g)
    gnorm = np.linalg.norm(g, axis=1)
    sensed = gnorm >= cfg['g_th']
    theta = np.where(sensed,
                     np.arctan2(g[:, 1], g[:, 0]) + cfg['noise'] * rng.standard_normal(n),
                     rng.uniform(0, 2*np.pi, n))
    return theta, sensed


def reflect(X, L):
    hi = L - 1
    X = np.where(X < 0, -X, X)
    return np.where(X > hi, 2*hi - X, X)


class Type1Cells:
    """Bağımsız Type I hücreler. Durum: konum, enerji. Hafıza yok."""

    def __init__(self, positions, cfg):
        self.cfg = cfg
        self.X = np.array(positions, float).reshape(-1, 2)
        n = len(self.X)
        self.E = np.full(n, cfg['E0'])
        self.alive = np.ones(n, bool)
        self.rng = np.random.default_rng(cfg['seed'])

    def step(self, env):
        c = self.cfg
        g = gradient_at(env, self.X)
        theta, sensed = type1_policy(g, self.rng, c)
        step = c['v0'] * c['dt'] * np.stack([np.cos(theta), np.sin(theta)], 1)
        step[~self.alive] = 0
        X_before = self.X.copy()
        self.X = reflect(self.X + step, c['L'])
        dE = -c['metab'] * c['dt'] * np.ones(len(self.X))
        for f in env.foods:
            if f['amount'] <= 0 or not f['on']:
                continue
            near = self.alive & (np.linalg.norm(self.X - f['pos'], axis=1) < c['eat_radius'])
            for i in np.where(near)[0]:
                bite = min(c['eat_rate'] * c['dt'], f['amount'])
                f['amount'] -= bite
                dE[i] += bite
        dz = env.in_danger(self.X)
        dE -= c['danger_rate'] * c['dt'] * dz
        self.E = np.where(self.alive, np.minimum(self.E + dE, 2.0), self.E)
        self.alive &= self.E > 0
        return dict(theta=theta, sensed=sensed, danger=dz, X_before=X_before)


def ring_positions(n, center, rmin, rmax, rng):
    r = rng.uniform(rmin, rmax, n)
    a = rng.uniform(0, 2*np.pi, n)
    return np.asarray(center) + np.stack([r*np.cos(a), r*np.sin(a)], 1)


def make_cfg(**kw):
    c = copy.deepcopy(DEFAULT_CFG)
    c.update(kw)
    return c
