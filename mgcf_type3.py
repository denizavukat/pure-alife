"""
mgcf_type3.py — Type III toplum (yerel bilgi): type3_simulation.ipynb'deki kodun aynısı.

İçerik: CFG3, SocialAgent, Society, hiyerarşi ölçüleri, Recorder.
Society._perceive ve Society._encounter, type3_complicated.ipynb'deki AwareSociety
tarafından genişletilmek üzere ayrı metotlar olarak yazılmıştır.
"""
import os, copy
import numpy as np
import pandas as pd
from mgcf_common import Environment, gradient_at, reflect, make_cfg
from mgcf_type2 import CFG2, Organism, transport, teach_food, teach_danger, run_org

CFG3 = dict(
    N=10,                # ajan sayısı
    nest=(50.0, 50.0),   # yuva: her ajan burada doğar, kendi koordinatının (0,0)'ı burası
    nest_r=3.0,          # yuvaya teslim yarıçapı
    enc_r=30.0,           # karşılaşma mesafesi
    perc_r=35.0,         # algı mesafesi (başkalarını görme)
    K_window=100.0,      # "yakın zamanda karşılaştıklarım" penceresi
    cooldown=10.0,       # aynı çift arasında iki karşılaşma arası en kısa süre
    # baskınlık
    eta_D=0.3, T_contest=0.15, push=3.0,
    # prestij
    eta_P=0.3,
    # ilişkilerin sönmesi
    lambda_R=0.002,
    # sosyal sürüş
    beta=3.0,
    base_contrib=1.0,   # sürekli küçük katkı eğilimi (prestijin başlayabilmesi için)
    # norm
    eta_n=0.5, conform=0.3, conform_up=0.1, lambda_n=0.0005, eta_s=0.3, kappa_s=10.0, zone_margin=6.0,
    # yuva deposu (proto-Type III)
    kappa_col=2.0, colony_decay=0.01,
    # kuşaklar
    lifespan=None,
    mode='combined',     # 'dominance' | 'prestige' | 'combined' | 'off'
)


class SocialAgent:
    """Type II organizma (değiştirilmeden) + sosyal kabuk."""
    _next_id = 0

    def __init__(self, cfg2, cfg3, gen, t, seed):
        self.id = SocialAgent._next_id; SocialAgent._next_id += 1
        self.gen, self.birth_t = gen, t
        self.org = Organism(cfg3['nest'], cfg2, seed=seed)     # yuvada doğar: x̂ = (0,0) = yuva
        self.carrying = False
        self.n = 0.0                 # norm: yasak bölgeyi onaylamama (0-1)
        self.colony = 0.0            # proto-III: yuvada algılanan depo açığı (taşınan sinyal)
        self.G = 0.0                 # algılanan sosyal gradyan
        self.v_other = np.zeros(2)   # en yakın görünen ajana yön (baskınlık)
        self.norm_push = np.zeros(2) # yasak bölgeden uzaklaştıran sosyal baskı
        self.avoid_push = np.zeros(2) # (type3_complicated) çok üsttekinden kaçınma
        self.deliveries = 0
        self.no_pi = False           # D6: yol entegrasyonu yok (yuvanın yerini bilemez)
        self.no_social_memory = False  # D6: kiminle karşılaştığını hatırlamaz
        self.drive_mag = 0.0
        self.org.extra_drive = self._social_drive

    # Organism.step bunu çağırır: Type II kararına eklenecek sosyal vektör
    def _social_drive(self, org, u_ext, mem, h):
        c3 = self.cfg3
        out = np.zeros(2)
        drive = max(self.G, 0.0)
        mode = c3['mode']
        contrib_w = 0.0
        if mode in ('prestige', 'combined'):
            # düzeltme: açken katkı sürüşü zayıflar (aksi halde ajanlar yük taşırken açlıktan ölüyordu)
            contrib_w += (c3['base_contrib'] + c3['beta'] * drive) * (1 - h)
        contrib_w += c3['kappa_col'] * self.colony
        if contrib_w > 0:
            if self.carrying:                                  # yuvaya dön: kendi koordinatında (0,0)
                v = -org.xhat
            else:                                              # yemeğe git: Type II'nin kendi temsilleri
                v = org.cfg['alpha'] * u_ext + org.cfg['gamma'] * mem['gM_food']
            nv = np.linalg.norm(v)
            if nv > 1e-9: out += contrib_w * v / nv
        if mode in ('dominance', 'combined') and drive > 0:
            nv = np.linalg.norm(self.v_other)
            if nv > 1e-9: out += c3['beta'] * drive * self.v_other / nv
        self.drive_mag = float(np.linalg.norm(out))
        return out + self.norm_push + self.avoid_push


class Society:
    def __init__(self, env, cfg2=None, cfg3=None, seed=0, zone=None, n_founder=None):
        self.cfg2 = copy.deepcopy(cfg2 or CFG2)
        self.cfg3 = dict(CFG3, **(cfg3 or {}))
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        N = self.cfg3['N']
        self.zone = zone              # yasak bölge adayı: (merkez, yarıçap) — görünür bir işaret
        self.D = np.zeros((N, N))     # D[i,j]: j'nin i'ye boyun eğmesi
        self.P = np.zeros((N, N))     # P[i,j]: j'nin i'ye değer vermesi
        self.last_meet = np.full((N, N), -1e9)
        self.store, self.store_target, self.store_use = 50.0, 50.0, 0.0
        self.store_clamp = None
        self.gen_count = np.zeros(N, int)
        self.agents = []
        life = self.cfg3['lifespan']
        for i in range(N):
            a = self._new_agent(0, seed * 1000 + i)
            if life: a.birth_t = -self.rng.uniform(0, life)      # yaşları dağınık başlat
            a.org.x_o = a.org.x_o + self.rng.uniform(-5, 5, 2); a.org.xhat = a.org.x_o - np.array(self.cfg3['nest'])
            self.agents.append(a)
        self.events = []
        self.absent = set()          # D5: gruptan çıkarılmış ajanlar (yuvaya dönmez, kimseyle karşılaşmaz)

    def _new_agent(self, gen, seed):
        a = SocialAgent(self.cfg2, self.cfg3, gen, self.t, seed)
        a.cfg3 = self.cfg3
        return a

    # ---------- yardımcılar ----------
    def positions(self):
        return np.array([a.org.x_o for a in self.agents])

    def status(self):
        return (self.D + self.P).sum(axis=1)

    def perceived_G(self, i):
        Rt = self.D + self.P
        K = np.where((self.t - self.last_meet[i] < self.cfg3['K_window']) & (np.arange(len(self.agents)) != i))[0]
        K = np.array([j for j in K if j not in self.absent], int)
        if len(K) == 0: return 0.0
        return float(np.mean(Rt[K, i] - Rt[i, K]))       # karşılaştıklarının bende gördüğü − benim onlarda gördüğüm (ters)

    def _perceive(self, i, a, X, dist, vis):
        # Yerel algı: G yalnızca karşılaşılanlarla, hedef = görünür en yakın ajan
        mode = self.cfg3['mode']
        a.G = self.perceived_G(i) if (mode != 'off' and not a.no_social_memory) else 0.0
        a.v_other = (X[vis[np.argmin(dist[i, vis])]] - X[i]) if len(vis) else np.zeros(2)
        a.avoid_push = np.zeros(2)

    def in_zone(self, x, margin=0.0):
        if self.zone is None: return False
        return np.linalg.norm(x - self.zone[0]) < self.zone[1] + margin

    def log(self, kind, i, j, winner=None):
        a, b = self.agents[i], (self.agents[j] if j is not None else None)
        self.events.append(dict(t=round(self.t, 2), tur=kind, i=a.id, j=(b.id if b else None),
                                kazanan=(self.agents[winner].id if winner is not None else None),
                                x=round(float(a.org.x_o[0]), 2), y=round(float(a.org.x_o[1]), 2)))

    # ---------- bir zaman adımı ----------
    def step(self, step_env=False):
        c3, dt = self.cfg3, self.cfg2['dt']
        mode = c3['mode']
        if step_env: self.env.step()
        X = self.positions(); N = len(self.agents)
        dist = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(dist, np.inf)

        # 1) karşılaşmalar (yalnızca yakın çiftler)
        act = [i for i in range(N) if i not in self.absent]
        for i in act:
            for j in act:
                if j <= i: continue
                if dist[i, j] < c3['enc_r'] and self.t - self.last_meet[i, j] >= c3['cooldown']:
                    self.last_meet[i, j] = self.last_meet[j, i] = self.t
                    self._encounter(i, j)

        # 2) her ajanın sosyal algısı (yerel)
        for i in act:
            a = self.agents[i]
            vis = np.array([j for j in np.where(dist[i] < c3['perc_r'])[0] if j not in self.absent], int)
            self._perceive(i, a, X, dist, vis)          # sosyal algı (alt sınıflar bunu değiştirir)
            a.norm_push = np.zeros(2)
            if self.zone is not None and self.in_zone(X[i], c3['zone_margin']) and len(vis):
                pressure = float(np.mean([self.agents[j].n for j in vis]))    # YALNIZCA şu an görünenlerin onaysızlığı
                away = X[i] - self.zone[0]; na = np.linalg.norm(away)
                if na > 1e-9: a.norm_push = c3['kappa_s'] * pressure * away / na
            if np.linalg.norm(a.org.x_o - np.array(c3['nest'])) < 15:          # yuvada depo açığı algılanır
                a.colony = max(a.colony, self.colony_deficit())
            a.colony *= (1 - c3['colony_decay'] * dt)

        # 3) Type II organizmalar adım atar (sosyal terim extra_drive'dan gelir)
        for i in act:
            a = self.agents[i]
            info = a.org.step(self.env)
            if a.no_pi: a.org.xhat = np.zeros(2)      # konum duygusu yok
            # norm: kendi deneyimiyle (hasar) onaysızlık doğar
            a.n = min(1.0, a.n + c3['eta_n'] * info['I_harm'] * dt)
            a.n *= (1 - c3['lambda_n'] * dt)
            # yük alma / teslim
            wants = (mode in ('prestige', 'combined')) or a.colony > 0
            if not a.carrying and wants:
                for f in self.env.foods:
                    if f['on'] and f['amount'] > 1 and np.linalg.norm(a.org.x_o - f['pos']) < self.cfg2['eat_radius']:
                        f['amount'] -= 1; a.carrying = True; break
            if a.carrying and np.linalg.norm(a.org.x_o - np.array(c3['nest'])) < c3['nest_r']:
                a.carrying = False; a.deliveries += 1; self.store += 1
                if mode in ('prestige', 'combined'):
                    X2 = self.positions()
                    for j in np.where(np.linalg.norm(X2 - a.org.x_o, axis=1) < c3['perc_r'])[0]:
                        if j != i:
                            self.P[i, j] += c3['eta_P'] * (1 - self.P[i, j]); self.log('tanıklık', i, j)
                self.log('teslim', i, None)
            # yaptırım: yasak bölgede görülen ajan prestij kaybeder
            if self.zone is not None and self.in_zone(a.org.x_o):
                X2 = self.positions()
                for j in np.where(np.linalg.norm(X2 - a.org.x_o, axis=1) < c3['perc_r'])[0]:
                    if j != i and self.agents[j].n > 0.05 and self.t - self.last_meet[i, j] >= c3['cooldown']:
                        self.last_meet[i, j] = self.last_meet[j, i] = self.t
                        self.P[i, j] = max(0.0, self.P[i, j] - c3['eta_s'] * self.agents[j].n)
                        self.log('yaptırım', i, j)

        # 4) ilişkiler söner, depo tüketilir
        self.D *= (1 - c3['lambda_R'] * dt); self.P *= (1 - c3['lambda_R'] * dt)
        self.store = max(0.0, self.store - self.store_use * dt)
        if self.store_clamp is not None: self.store = self.store_clamp

        # 5) kuşaklar: ömrü dolan ölür, yerine yuvada boş bellekli yeni ajan
        for i in act:
            a = self.agents[i]
            old_age = c3['lifespan'] and self.t - a.birth_t >= c3['lifespan']
            if old_age or not a.org.alive:
                    if not a.org.alive: self.log('açlıktan ölüm', i, None)
                    self.gen_count[i] += 1
                    na = self._new_agent(self.gen_count[i], int(self.rng.integers(1e9)))
                    self.agents[i] = na
                    self.D[i, :] = self.D[:, i] = 0; self.P[i, :] = self.P[:, i] = 0
                    self.last_meet[i, :] = self.last_meet[:, i] = -1e9
                    self.log('doğum', i, None)
        self.t += dt

    def colony_deficit(self):
        return float(np.clip(1 - self.store / self.store_target, 0, 1))

    def _encounter(self, i, j):
        c3 = self.cfg3; mode = c3['mode']
        a, b = self.agents[i], self.agents[j]
        # norm uyumu: iki taraf birbirinin onaysızlığına yaklaşır
        if self.zone is not None:
            # kültürel aktarım: genç olan yaşlıdan güçlü, yaşlı gençten zayıf öğrenir
            ni, nj = a.n, b.n
            age_i, age_j = self.t - a.birth_t, self.t - b.birth_t
            ci = c3['conform'] if age_j > age_i else c3['conform'] * c3['conform_up']
            cj = c3['conform'] if age_i > age_j else c3['conform'] * c3['conform_up']
            a.n += ci * (nj - ni); b.n += cj * (ni - nj)
        if mode in ('dominance', 'combined'):
            p = 1 / (1 + np.exp(-(self.D[i, j] - self.D[j, i]) / c3['T_contest']))
            w, l = (i, j) if self.rng.random() < p else (j, i)
            self.D[w, l] += c3['eta_D'] * (1 - self.D[w, l])
            self.D[l, w] *= (1 - c3['eta_D'])
            lo, wo = self.agents[l].org, self.agents[w].org
            away = lo.x_o - wo.x_o; na = np.linalg.norm(away)
            away = away / na if na > 1e-9 else np.array([1.0, 0.0])
            transport(lo, reflect(lo.x_o + c3['push'] * away, self.cfg2['L']))   # kaybeden itilir (hissederek)
            self.log('çekişme', i, j, winner=w)
        else:
            self.log('karşılaşma', i, j)

    def run(self, T, step_env=False, recorder=None, every=50.0):
        n = int(round(T / self.cfg2['dt'])); k_every = int(round(every / self.cfg2['dt']))
        for s in range(n):
            if recorder is not None and s % k_every == 0: recorder.snapshot(self)
            self.step(step_env)
        if recorder is not None: recorder.snapshot(self)


# ---------- hiyerarşi ölçüleri ----------
def dominance_relation(Rt, eps=1e-3):
    n = len(Rt); V = np.full((n, n), 0.5); np.fill_diagonal(V, 0)
    for i in range(n):
        for j in range(n):
            if i != j and max(Rt[i, j], Rt[j, i]) > eps:
                V[i, j] = 1.0 if Rt[i, j] > Rt[j, i] else (0.0 if Rt[i, j] < Rt[j, i] else 0.5)
    return V

def triad_transitivity(Rt, eps=1e-3):
    # Grup büyüklüğünden bağımsız doğrusallık: üç çifti de belli olan üçlülerden kaçı geçişli?
    # (Shizuka & McDonald 2012'deki üçlü geçişlilik fikri)
    n = len(Rt); known = np.maximum(Rt, Rt.T) > eps; dom = (Rt > Rt.T).astype(int)
    trans = cyc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not known[i, j]: continue
            for k in range(j + 1, n):
                if not (known[i, k] and known[j, k]): continue
                wins = [dom[i, j] + dom[i, k], dom[j, i] + dom[j, k], dom[k, i] + dom[k, j]]
                if sorted(wins) == [0, 1, 2]: trans += 1
                else: cyc += 1
    return (trans / (trans + cyc)) if trans + cyc else np.nan, trans + cyc

def known_pair_fraction(Rt, eps=1e-3):
    n = len(Rt); known = np.maximum(Rt, Rt.T) > eps
    return float(known[np.triu_indices(n, 1)].mean())

def coef_var(s):
    m = np.mean(s)
    return float(np.std(s) / m) if m > 1e-12 else 0.0

def landau_h(Rt):
    V = dominance_relation(Rt); n = len(V); v = V.sum(1)
    return float(12 / (n**3 - n) * np.sum((v - (n - 1) / 2)**2))

def steepness(s):
    s = np.sort(s)[::-1]; n = len(s)
    if s.max() - s.min() < 1e-12: return 0.0
    sn = (s - s.min()) / (s.max() - s.min())
    return float(-np.polyfit(np.arange(n), sn, 1)[0] * (n - 1))

def gini(s):
    s = np.sort(np.maximum(s, 0)); n = len(s)
    if s.sum() < 1e-12: return 0.0
    return float((2 * np.sum((np.arange(1, n + 1)) * s) / (n * s.sum())) - (n + 1) / n)

def kendall_tau(a, b):
    n = len(a); c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            c += s > 0; d += s < 0
    return float((c - d) / max(c + d, 1))


class Recorder:
    def __init__(self):
        self.hier, self.rel, self.agents, self.summary = [], [], [], []
        self.prev_s = None

    def snapshot(self, soc):
        t = round(soc.t, 2); s = soc.status(); Rt = soc.D + soc.P
        rank = (-s).argsort().argsort() + 1
        for i, a in enumerate(soc.agents):
            self.hier.append(dict(t=t, ajan_id=a.id, kusak=a.gen, statu=round(float(s[i]), 4), sira=int(rank[i]),
                                  baskinlik=round(float(soc.D[i].sum()), 4), prestij=round(float(soc.P[i].sum()), 4),
                                  karsilasilan=int(np.sum(soc.t - soc.last_meet[i] < soc.cfg3['K_window']))))
            self.agents.append(dict(t=t, ajan_id=a.id, kusak=a.gen, canli=a.org.alive,
                                    x=round(float(a.org.x_o[0]), 2), y=round(float(a.org.x_o[1]), 2),
                                    enerji=round(float(a.org.E), 3), aclik=round(a.org.hunger(), 3),
                                    sosyal_gradyan=round(a.G, 4), sosyal_surus=round(a.drive_mag, 4), norm=round(a.n, 4), yuk=a.carrying,
                                    teslim=a.deliveries))
            for j, b in enumerate(soc.agents):
                if i != j and Rt[i, j] > 1e-4:
                    self.rel.append(dict(t=t, i=a.id, j=b.id, D_ij=round(float(soc.D[i, j]), 4),
                                         P_ij=round(float(soc.P[i, j]), 4), R_ij=round(float(Rt[i, j]), 4)))
        tau = kendall_tau(self.prev_s, s) if self.prev_s is not None and len(self.prev_s) == len(s) else np.nan
        tt, ntri = triad_transitivity(Rt)
        self.summary.append(dict(t=t, dogrusallik_h=round(landau_h(Rt), 4),
                                 ucgen_gecislilik=(round(tt, 4) if tt == tt else np.nan), bilinen_ucgen=ntri,
                                 bilinen_cift_orani=round(known_pair_fraction(Rt), 4), cv=round(coef_var(s), 4),
                                 diklik=round(steepness(s), 4),
                                 gini=round(gini(s), 4), kararlilik_tau=tau, statu_varyansi=round(float(np.var(s)), 5),
                                 depo=round(soc.store, 2)))
        self.prev_s = s.copy()

    def tables(self, soc):
        return dict(hiyerarsi=pd.DataFrame(self.hier), iliskiler=pd.DataFrame(self.rel),
                    karsilasmalar=pd.DataFrame(soc.events), ajanlar=pd.DataFrame(self.agents),
                    ozet=pd.DataFrame(self.summary))

    def save(self, soc, folder):
        os.makedirs(folder, exist_ok=True)
        tabs = self.tables(soc); warn = []
        for name, df in tabs.items():
            df.to_csv(os.path.join(folder, f"type3_{name}.csv"), index=False)
        with pd.ExcelWriter(os.path.join(folder, "type3_sonuclar.xlsx"), engine="openpyxl") as xw:
            for name, df in tabs.items():
                if len(df) > 1_048_000:
                    warn.append(name); df = df.iloc[:1_048_000]
                df.to_excel(xw, sheet_name=name[:31], index=False)
        return tabs, warn
