"""時刻 t のコマを描く。使い方:
  python render.py still out.png a1+3 b2+4 ...   一覧画像
  python render.py chunk i N out.mp4             全体を N 分割した i 番目
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
import engine as E, physics as ph
from hud import *
from script import SCRIPT

HERE = Path(__file__).parent; FPS = 30; SH = .75/FPS
DUR = json.loads((HERE/"build/durations.json").read_text()); LINES = SCRIPT["all"]; SUBS = {k: s for k, s, _ in LINES}
GAP, T, t = .5, {}, 3.4
for k, *_ in LINES:
    t += {"b1": .5, "c1": .6, "d1": 1.6, "e1": .5}.get(k, 0); T[k] = t; t += DUR[k]+GAP
END = t+4.6
rng = np.random.default_rng(7); U = rng.random
WH, BL, OR, GR, PK, SI = (1, 1, 1), (.30, .62, 1.), (1., .52, .18), (.35, 1., .55), (1., .4, .75), (.85, .9, 1.)
DUST = rng.uniform([-1, 0, -1], [1, 1, 1], (1400, 3))


def cam(*k):
    """(時刻, 視点, 注視点, 傾き[度], 画角) を滑らかに結ぶ。"""
    f = PchipInterpolator([q[0] for q in k], [[*q[1], *q[2], *(q[3:] or (0, 65))] for q in k]); a, b = k[0][0], k[-1][0]
    def g(t):
        v = f(np.clip(t, a, b)); e, c = v[:3], v[3:6]; d = c-e; d = d/np.linalg.norm(d); up = np.array([0, 0, 1.]) if abs(d[2]) < .995 else np.array([0, 1., 0]); s = np.cross(d, up); s /= np.linalg.norm(s); w = np.cross(s, d); r = np.radians(v[6]); return e, c, w*np.cos(r)+s*np.sin(r), v[7]
    return g
def shake(c, t0, amp=.12):
    def g(t):
        e, *r = c(t); u = t-t0; q = amp*np.exp(-u*5)*(u > 0); return (e+q*np.array([np.sin(71*u), 0, np.cos(83*u)]), *r)
    return g
def pch(*k): f = PchipInterpolator(*zip(*k)); return lambda t: f(np.clip(t, k[0][0], k[-1][0]))
def dust(S, y, x=16, z=9, col=(.45, .65, 1.), i=.55, span=70):
    """止まっている細かい塵。カメラが動くと残像が伸びる。"""
    p = DUST*[x, span, z]; p[:, 1] = (p[:, 1]-y+span*.3) % span+y-span*.3; p = p[(abs(p[:, 0]) > 2.2) | (abs(p[:, 2]) > 2.2)]; S.seg(p, p, col, i, .016)
def poly(S, p, col, i=1., w=.02): S.seg(p[:-1], p[1:], col, i, -w)


# ---------- 装置 ----------
WALL = [E.box(a, b, -.12, .12, -2.6, 2.4) for a, b in ((-9, -1.35), (-.65, .65), (1.35, 9))]
PANEL = E.box(-6, 6, ph.D, ph.D+.15, -2.6, 2.4); GUN = E.lathe([(.05, -1.6), (.5, -1.6), (.55, -.4), (.3, .3), (.22, .9), (.12, .95)], 28)
UP = E.prism([(-.12, .95), (.12, .95), (1.3, 2.), (1.3, 2.8), (-1.3, 2.8), (-1.3, 2.)], 0, ph.L); LO = [E.prism(q, 0, ph.L) for q in ([(-1.3, -2.8), (1.3, -2.8), (1.3, -1.5), (-1.3, -1.5)], [(.55, -1.5), (1.3, -1.5), (1.3, -.95), (1.05, -.95)], [(-1.3, -1.5), (-.55, -1.5), (-1.05, -.95), (-1.3, -.95)])]
SGP = E.box(-3.2, 3.2, ph.S, ph.S+.15, -2.8, 2.8); STOP = E.box(-.55, .55, 0, .12, -.5, .5); SCR3 = E.box(-2.2, 2.2, 0, .12, -2.6, 2.6)
_z = np.linspace(-.92, .92, 14); FL = np.concatenate([np.stack([np.c_[x := c/(1+.55*_z), 0*x+y, _z][:-1], np.c_[x, 0*x+y, _z][1:]], 1) for c in np.linspace(-.8, .8, 7) for y in np.linspace(.4, 4.6, 5)])


def slits(S, y=0, panel=True, gun=True):
    for m, e in WALL: S.mesh(m, base=(.05, .06, .09), ref=.2); S.edges(e, i=1.1)
    if panel: S.mesh(PANEL[0], base=(.018, .022, .035), rim=(.05, .1, .2), ref=.1); S.edges(PANEL[1], i=.6)
    if gun: S.mesh(GUN, E.place((0, -17, 0), (0, 1, 0)), (.25, .27, .32), (.5, .7, 1.))
    dust(S, y)
def magnet(S, M=None, lines=True, scr=True):
    M = np.eye(4) if M is None else M
    S.mesh(UP[0], M, (.30, .05, .05), (1., .35, .25)); S.edges(UP[1], (1., .35, .25), .9, M=M)
    for m, e in LO: S.mesh(m, M, (.04, .07, .28), (.3, .5, 1.)); S.edges(e, (.3, .5, 1.), .8, M=M)
    if lines: S.edges(FL, (.55, .75, 1.), .16, .008, M=M)
    if scr: S.mesh(SGP[0], base=(.018, .022, .035), rim=(.05, .1, .2), ref=.1); S.edges(SGP[1], i=.6)
def atom(S, p, mu, col, s=1.): S.mesh(E.BALL, E.place(p, s=.10*s), (.34, .36, .42), (.35, .45, .6), ref=.5); col = np.asarray(col)*.55; S.mesh(E.ARROW, E.place(p, mu, .26*s), col, col*.5, emi=.45, ref=.05)
def hits(S, p, age, col, w=.032, i=.8):
    """着弾点。当たった直後は大きく光る。"""
    k = np.exp(-np.clip(age, 0, 9)*7); S.seg(p, p, np.asarray(col)*(1-.5*k[:, None])+.5*k[:, None], i+2.5*k, w*(1+2.2*k))


# ---------- 粒子の標本 (乱数の種は固定) ----------
X = np.linspace(-5.6, 5.6, 2241); NC = 1700
C_J = U(NC) < .5; C_X = np.where(C_J, ph.sample(ph.n1(X), X, NC, rng), ph.sample(ph.n2(X), X, NC, rng)); C_Z, C_S = rng.uniform(-1.5, 1.7, NC), np.where(C_J, -1, 1)+rng.normal(0, .12, NC)
C_T = np.sort(rng.uniform(T["b2"]+1.2, T["b4"]-.9, NC))
NQ = 6000; Q_X, Q_Z = ph.sample(ph.n12(X), X, NQ, rng), rng.uniform(-1.6, 1.8, NQ); _u = np.linspace(0, 9, 9001); Q_T = T["b4"]+.35+np.interp(np.arange(1, NQ+1), np.exp(1.36*_u)+1.2*_u-1, _u)
Q_T[-1] = min(Q_T[-1], T["b5"]); NM = 2600
M_C = rng.uniform(-1, 1, NM); M_X, M_N, M_P = rng.uniform(-1.6, 1.6, NM), rng.normal(0, .09, NM), rng.uniform(0, 2*PI, NM); M_T = np.sort(rng.uniform(T["c3"]+.9, T["c4"]-.8, NM)); M_Q = np.where(U(NM) < .5, 1., -1.); M_TQ = np.sort(T["c4"]+.15+2.6*U(NM)**1.5)


# ---------- 場面: 部品 ----------
BY = lambda t: 17*t-20; BP = lambda t: np.stack([0*np.asarray(t), BY(np.asarray(t)), -2.35+4*3.4*(q := (np.asarray(t)/1.3) % 1)*(1-q)], -1)
def m_ball(t):
    S = E.Scene(); y = BY(t); dust(S, y); p = BP(t); S.mesh(E.BALL, E.place(p, s=.28), (.9, .55, .2), (1., .7, .3), emi=.35); S.seg(BP(t-SH), p, OR, .5, .2)
    poly(S, BP(np.linspace(t-1.6, t, 60)), OR, .55, .035); f = BP(t+np.arange(.05, 4, .05)); S.seg(f, f, (.6, .85, 1.), .9, .035)
    for q in np.arange(np.floor(y/12)*12-24, y+110, 12): S.seg([[-6.5, q, -2.6], [6.5, q, -2.6]], [[-6.5, q, 5], [6.5, q, 5]], (.15, .45, 1.), 1., .05)
    return S
def m_b1(t):
    S = E.Scene(); p = np.array([EX(t), EY(t), .1]); o = np.array([EX(t-SH), EY(t-SH), .1]); slits(S, p[1], gun=False)
    if t < IM: S.seg(o, p, (.7, .9, 1.), 3, .09); tt = np.linspace(t-.5, t, 40); poly(S, np.stack([EX(tt), EY(tt), 0*tt+.1], 1), (.3, .65, 1.), .8, .04)
    else:
        u = t-IM; a = np.linspace(0, 2*PI, 60); r = 3.5*u**.6; q = np.c_[EX(IM)+r*np.cos(a), 0*a+ph.D-.03, .1+r*np.sin(a)]; poly(S, q, (.5, .8, 1.), 2*np.exp(-3*u), .05); hits(S, np.array([[EX(IM), ph.D-.03, .1]]), np.array([u]), (.6, .9, 1.), .07, 1.5); S.flash = .3*np.exp(-14*u)
    S.rush = 2.5; return S
def m_classic(t):
    S = E.Scene(); slits(S, 0); V = 20.; age = t-C_T; col = np.where(C_J[:, None], BL, OR); hp = np.c_[C_X, 0*C_X+ph.D-.03, C_Z]; k = age >= 0; hits(S, hp[k], age[k], col[k])
    f = (age < 0) & (age > -28/V); y = ph.D+age*V
    def pos(y): return np.stack([np.where(y < 0, C_S*(y+16)/16, C_S+(C_X-C_S)*y/ph.D), y, C_Z*(y+16)/28], 1)
    S.seg(pos(y-V*SH*1.6)[f], pos(y)[f], col[f], 1.6, .045); return S
def m_hits(t, fringe=True):
    S = E.Scene(); slits(S, 2); age = t-Q_T; k = age >= 0; hits(S, np.c_[Q_X, 0*Q_X+ph.D-.03, Q_Z][k], age[k], (.22, .70, 1.), .022, .5)
    a = smooth(t, T["b5"]+.6, T["b5"]+1.4)*(t < T["b6"])*fringe
    if a: S.seg([[s*ph.XD+d, ph.D-.05, -2] for s in (1,) for d in (-.17, .17)], [[s*ph.XD+d, ph.D-.05, 2.1] for s in (1,) for d in (-.17, .17)], (1., .12, .12), a*3, -.022)
    S.seg([[-1, 0, -2.5], [1, 0, -2.5]], [[-1, 0, 2.3], [1, 0, 2.3]], (.3, .7, 1.), .35, .12); return S
VW = 2.6
def m_wave(yc, wy, dots=False):
    def f(t):
        S = E.Scene(); slits(S, 0); S.wave = dict(K=ph.K, SIG=ph.SIG, A=ph.A, h=1.15, yc=float(yc(t)), wy=wy, on=1., om=float((ph.K*VW/2*t) % (2*PI)))
        if dots: hits(S, np.c_[Q_X, 0*Q_X+ph.D-.03, Q_Z], np.full(NQ, 9.), (.22, .70, 1.), .022, .5)
        return S
    return f
def fly(S, y, y1, s, x, n, col, hide=ph.S, w=.045):
    f = (y > -30) & (y < hide); g = lambda v: np.stack([x, v, ph.defl(v, s)+n], 1); S.seg(g(y1)[f], g(y)[f], col[f] if np.ndim(col) > 1 else col, 1.5, w)
def mucol(c): c = np.clip(np.asarray(c, float), -1, 1)[..., None]; w = np.array([.75, .75, .8]); return np.where(c > 0, w+(np.array(BL)-w)*c, w+(np.array(OR)-w)*-c)
def grid_sg(S): S.grid = (-4.2, (.10, .32, .75), .8)
A_Y = np.r_[-26, -29.2, -32.6, np.sort(rng.uniform(-75, -20, 74))[::-1]]; A_C = np.r_[.75, -.6, .1, rng.uniform(-1, 1, 74)]; A_X = np.r_[0, .5, -.5, rng.uniform(-.75, .75, 74)]; A_P = rng.uniform(0, 2*PI, 77)
FLOW = pch((T["c1"]-.4, 0), (T["c1"]+1, 7), (T["c1"]+4.2, 26), (T["c2"], 30), (T["c2"]+3, 34), (T["c3"], 40))
def m_atoms(t):
    S = E.Scene(); grid_sg(S); magnet(S); y, y1 = A_Y+FLOW(t), A_Y+FLOW(t-SH); dust(S, float(y[0]))
    for i in np.where((y > -14) & (y < ph.S))[0]:
        c = A_C[i]; s = np.sqrt(1-c*c); a = A_P[i]+7*max(0, y[i])*.9; p = (A_X[i], y[i], float(ph.defl(y[i], c))); atom(S, p, (s*np.cos(a), s*np.sin(a), c), mucol(c))
        tt = np.linspace(max(y[i]-2.5, -14), y[i], 12); poly(S, np.c_[0*tt+A_X[i], tt, ph.defl(tt, c)], mucol(c), .45, .018)
    S.rush = 2*(t < T["c1"]+4.5); return S
def m_band(t):
    S = E.Scene(); grid_sg(S); magnet(S); dust(S, 4); age = t-M_T; col = mucol(M_C); k = age >= 0; hits(S, np.c_[M_X, 0*M_X+ph.S-.03, ph.ZMAX*M_C+M_N][k], age[k], col[k]*np.array([.9, .9, .9]), .022, .42); y = ph.S+age*22; fly(S, y, y-22*SH*1.5, M_C, M_X*np.clip(.5+y/28, .5, 1), M_N, col); return S
def m_two(t):
    S = E.Scene(); grid_sg(S); magnet(S); dust(S, 4); age = t-M_TQ; col = mucol(M_Q); k = age >= 0; hits(S, np.c_[M_X, 0*M_X+ph.S-.03, ph.ZMAX*M_Q+M_N][k], age[k], col[k]*np.array([.9, .9, .9]), .022, .42); y = ph.S+age*24; fly(S, y, y-24*SH*1.5, M_Q, M_X*np.clip(.5+y/28, .5, 1), M_N, col); S.flash = .4*np.exp(-9*max(0, t-T["c4"]+.3))*(t < T["d1"]-1); return S

# 連続した三台: 各段は (原点, 進行方向, 上向き)。次の段は選んだビームに沿って置く
LS, Q3, EE, SB = 4., .05, 6.2, 5.2; SL = Q3*LS; DE = float(ph.defl(EE, 1, Q3, LS)); unit = lambda v: v/np.linalg.norm(v)
def nxt(o, f, u): g = unit(f+SL*u); v = unit(u-(u@g)*g); return o+EE*f+DE*u, g, v
O1, F1, U1 = np.zeros(3), np.array([0, 1., 0]), np.array([0, 0, 1.]); O2, F2, V1 = nxt(O1, F1, U1); U2 = np.cross(F2, V1); O3, F3, V2 = nxt(O2, F2, U2); U3 = unit(V1-(V1@F3)*F3); DS = 11.
ST = ((O1, F1, U1), (O2, F2, U2), (O3, F3, U3))
def pos3(d, s1, s2, s3):
    d = np.asarray(d, float); q = lambda st, x, s: st[0]+st[1]*x[..., None]+st[2]*ph.defl(x, s, Q3, LS)[..., None]; a = q(ST[0], d, s1); b = q(ST[1], d-EE, s2); c = q(ST[2], d-2*EE, s3)
    return np.where((d < EE)[..., None], a, np.where((d < 2*EE)[..., None], b, c))
NP = 2700; P_S = np.where(U((3, NP)) < .5, 1., -1.); P_D = np.sort(rng.uniform(0, 594, NP)); P_N = rng.normal(0, .035, (NP, 3)); END3 = 2*EE+DS
DD = pch((T["d1"]-.5, -13), (T["d1"]+1.2, -6), (T["d1"]+3, 1), (T["d1"]+4.6, 5.4), (T["d1"]+6.2, EE+1.5), (T["d2"], EE+4.2), (T["d2"]+1.6, 2*EE-.6), (T["d2"]+3.6, 2*EE+3.2), (T["d2"]+5.6, 2*EE+7), (T["d3"], 2*EE+7.6))
def m_seq(t):
    S = E.Scene(); grid_sg(S); lead = 22*(t-T["d1"])+20
    for o, f, u in ST: M = np.eye(4); M[:3, :3] = np.c_[np.cross(f, u)*.8, f*(LS/ph.L), u*.8]; M[:3, 3] = o; magnet(S, M, False, False)
    for o, f, u in ST[:2]: M = np.eye(4); M[:3, :3] = np.c_[np.cross(f, u), f, u]; M[:3, 3] = o+f*SB+u*ph.defl(SB, -1, Q3, LS); S.mesh(STOP[0], M, (.10, .11, .13)); S.edges(STOP[1], (1., .75, .3), .9, M=M)
    M = np.eye(4); M[:3, :3] = np.c_[np.cross(F3, U3), F3, U3]; M[:3, 3] = O3+F3*DS; S.mesh(SCR3[0], M, (.018, .022, .035), (.05, .1, .2), ref=.1); S.edges(SCR3[1], M=M)
    d = lead-P_D; s1, s2, s3 = P_S[0], P_S[1], P_S[2]; stop = np.where(s1 < 0, SB, np.where(s2 < 0, EE+SB, END3)); c = np.where((d > 1.2)[:, None], np.where(s1[:, None] > 0, BL, OR), SI); c = np.where((d > EE+1.2)[:, None], np.where(s2[:, None] > 0, GR, PK), c); c = np.where((d > 2*EE+1.2)[:, None], np.where(s3[:, None] > 0, BL, OR), c)
    f = (d < stop) & (d > -26); S.seg(pos3(d-22*SH*1.6, s1, s2, s3)[f]+P_N[f], pos3(d, s1, s2, s3)[f]+P_N[f], c[f], 1.5, .04)
    k = (d >= stop) & (stop < END3) & (d < stop+4); S.seg(pos3(stop, s1, s2, s3)[k]+P_N[k]*2, pos3(stop, s1, s2, s3)[k]+P_N[k]*2, (1., .8, .4), 1.8*np.exp(-(d-stop)[k]*.8), .05)
    k = (d >= END3) & (stop == END3); hits(S, pos3(np.full(NP, END3-.04), s1, s2, s3)[k]+(P_N[k]@np.c_[np.cross(F3, U3), F3*0, U3].T)*2.4, (d-END3)[k]/22, np.where(s3[k, None] > 0, BL, OR), .035, .9); dust(S, float(DD(t)), 20, 9); return S
def c_seq(t):
    d = float(DD(t)); a = d-3.4; one = lambda x: pos3(np.array(x), 1., 1., np.array(0.)); u = unit(U1+(U2-U1)*smooth(a, EE-3, EE+1)) if a < EE+3 else unit(U2+(U3-U2)*smooth(a, 2*EE-3, 2*EE+1)); p = one(a); return p+u*.62+np.cross(F1, u)*.55, one(d+2.5), u, 74


# ---------- カメラ ----------
B1 = T["b1"]; EY = pch((B1-.5, -34), (B1+1.6, -21), (B1+3.7, 0), (B1+4.5, ph.D), (B1+9, ph.D+.001)); EX = pch((B1-.5, 0), (B1+2, -.1), (B1+3.7, -1), (B1+4.5, -1.7), (B1+9, -1.7001)); IM = B1+4.5
def c_b1(t): y = float(EY(t)); b = float(EY(t-.33)); k = smooth(t, IM-.1, IM+1.6); return shake(lambda t: (np.array([float(EX(t-.33))*(1-k)-3.2*k, min(b, 7.6)-1.2*(1-k)-2.*k, .55+.8*k]), np.array([float(EX(t+.15)), y+4, .15]), np.array([.10*np.sin(2*t), 0, 1]), 78), IM)(t)
def c_ball(t):
    e = PchipInterpolator([0, 3, 6, 9, 12], [[-3, -7, 1.2], [-4.5, -5.5, -.6], [4, -6.5, 1.8], [5.5, 2, .2], [2, 7.5, 1.4]])(np.clip(t, 0, 12)); p = np.array([0, BY(t), .2]); return p+e, p+[0, 4*(1-smooth(t, 6, 10)), 0], np.array([.18*np.sin(.9*t), 0, 1]), 74
A2, B2, B3, B4, B5, B6, B7, C1, C2, C3, C4, D1, D3, E1, E2 = (T[k] for k in "a2 b2 b3 b4 b5 b6 b7 c1 c2 c3 c4 d1 d3 e1 e2".split())
m2 = (A2+B1-.8)/2
c_a2a = cam((A2-.3, (-2.6, -13, .5), (-.9, 0, .1), -14, 82), ((A2-.3+m2)/2+.15, (-1, 0, .2), (0, 12, 0), 0, 82), (m2, (.4, 9.4, .3), (.6, 20, 0), 12, 82)); c_a2b = cam((m2, (3, -9, 1.5), (0, 2, 0), 14, 80), (B1-.5, (-.1, 6, .1), (0, 16, 0), -10, 80))
c_cl = cam((B2-.3, (-7, -15, 3.4), (0, 0, 0), 0, 62), (B2+3, (-7.5, -6, 4.2), (0, 3, 0), 3, 62), (B2+6, (-5, 1, 3.4), (.8, 12, 0), 0, 62), (B3+2, (-1, 2.2, 1.4), (2.4, 12, -.2), 0, 62), (B4-.3, (.6, 3.6, .8), (2.6, 12, -.2), 0, 62))
c_hi = cam((B4-.3, (-1.4, 9.2, .7), (.2, 12, .1), 8, 60), (B4+2.2, (-1, 8, .6), (.4, 12, .1), 4, 60), (B4+5.2, (-4.6, 3.2, 2.2), (1.2, 12, -.1), -3, 60), (B5+.3, (-3, 3, 1.6), (2., 12, 0), 0, 60), (B5+2.2, (1.2, 8.6, .2), (1.75, 12, .0), 0, 58), (B5+4.8, (-.9, 9., 1.2), (1.8, 12, -.1), 7, 60), (B6-.3, (.2, 10., -.7), (1.6, 12, .1), -4, 62))
YC = lambda t: -7.4+VW*(t-B6+.3); c_wv = cam((B6-.3, (-3.4, -12, .55), (-1.4, -3, -.1), 10, 80), (B6+1.6, (-1.6, -4.6, .75), (-.9, 3, .1), 4, 80), (B6+2.9, (-1, 0, .78), (-.3, 7, 0), 0, 80), (B6+4.2, (-1.2, 2.6, 1.8), (.1, 9, -.4), -4, 76), (B6+6, (-3.4, 3.2, 4.2), (.6, 8.6, -.6), -8, 70), (B7-.3, (-3.8, 3.4, 5), (.6, 9, -.6), -8, 68))
c_st = cam((B7-.3, (-6, -3, 5.4), (0, 5, -.6), -6, 62), (B7+2.6, (-2.5, .5, 9.5), (.9, 6, -.6), 0, 60), (B7+5, (.8, 3.2, 5.4), (1.4, 9.5, -.6), 0, 62), (C1-.3, (1.7, 5.6, 1.2), (1.9, 12, 0), 0, 66))
def c_at(t): y = float(A_Y[0]+FLOW(t)); return cam((C1-.3, (-1.6, y-3.2, .7), (0, y+3, 0), 12, 78), (C1+2.6, (.9, y-2.6, .45), (0, y+3, 0), -8, 78), (C1+4.6, (.75, y-2.8, .25), (.0, y+3, .1), 0, 74), (C2+1.4, (2.6, 1.0, .3), (0, 3.2, .0), 0, 66), (C2+4., (4.0, 4.6, .5), (0, 5.2, .05), -3, 64), (C3-.3, (3.0, 9.6, .9), (0, 5.6, .1), 4, 64))(t)
c_bd = cam((C3-.3, (3.2, 1.2, .9), (.2, 9, 0), 0, 66), (C3+3.6, (3.4, 4.5, 1.5), (-1.6, 14, 0), 4, 62), (C4-.4, (.6, 6.6, .5), (-1.7, 14, 0), 0, 60)); c_tw = shake(cam((C4-.4, (-3, 0, .9), (0, 12, 0), -16, 80), (C4+.9, (-.4, 5.8, .3), (-1.4, 14, 0), 0, 64), (D1-.5, (-.2, 6.8, .1), (-1.6, 14, 0), 2, 60)), C4+.2, .07)
c_wd = cam((D3-.4, (9, -11, 2), (1.5, 5, 2.2), 8, 66), (D3+2.6, (16.5, 1, 5), (1.5, 8, 3.2), 0, 62), (D3+6, (17, 13, 8), (1.6, 9, 3.6), -4, 60), (E1-.4, (11, 24, 6), (1.8, 12, 3), 0, 60))
e1a, e1b = E1+2.55, E1+5.35; c_e1b = cam((e1a, (-5, 4, 2.4), (.5, 12, 0), 12, 64), (e1b, (-1.2, 7.4, .7), (.1, 12, 0), -4, 60)); c_e1c = cam((e1b, (3.8, 3, 1.4), (0, 14, 0), -12, 66), (E2-.3, (.6, 8.6, .2), (0, 14, 0), 4, 60))
c_e2 = cam((E2-.3, (2.6, -9, .9), (1, 0, 0), -12, 84), (E2+2, (1.0, .3, .82), (.4, 8, 0), 0, 84), (E2+4.2, (.4, 4.6, 2.2), (0, 12, 0), 5, 74), (E2+8, (-2.2, 4.6, 4.2), (.2, 11, -.4), -6, 70), (END, (1.6, 3.6, 5.6), (0, 11, -.4), 0, 66))


# ---------- 数式とグラフ ----------
def tag(F, s, col, a): el = text(s, 32, INK, True); F.rect(60, 48, el.width+56, 62, "#05070F", .72*a, 12); F.rect(60, 48, 8, 62, col, a, 4); F.put(el, 92, 80, a, "l")
def graph(F, x, y, w, h, a, r=5.4, top=.40): F.card(x-50, y-54, w+90, h+118, a); return Graph(F, x, y, w, h, (-r, r), (0, top), a)
def curve(g, f, col, w=4.5, dash=(), x0=5.4): x = np.linspace(-x0, x0, 500); g.line(x, f(x), col, 1, w, dash)
def hist(g, x, n, scale, col, a=.5, bins=40, r=5.4):
    h, e = np.histogram(x, bins, (-r, r)); h = h*scale/max(n, 1)*bins/(2*r)
    for v, l in zip(h, e): g.F.rect(float(g.X(l))+1, float(g.Y(min(v, g.yr[1]))), g.w/bins-2, g.y+g.h-float(g.Y(min(v, g.yr[1]))), col, a*g.a)
AR = np.trapezoid(ph.n1(X), X)
def h_ball(F, t):
    a = smooth(t, .3, .8)*(1-smooth(t, 2.7, 3.2)); F.rect(0, 0, W, H, "#05070F", .45*a); F.put(text("古典力学が破綻する、二つの実験", 80, INK, True), W/2, 460, a); F.put(text("二重スリット　／　シュテルン＝ゲルラッハ", 38, MU), W/2, 575, a)
    A = T["a1"]; a = smooth(t, A+2.2, A+2.8); F.card(1240, 70, 620, 250, a); F.put(math(r"M\,\dfrac{d^2\mathbf{r}}{dt^2}=\mathbf{F}(\mathbf{r})", 24), 1550, 140, a); F.put(math(r"\mathbf{r}(0),\ \mathbf{v}(0)\ \Rightarrow\ \mathbf{r}(t)", 21, YE), 1550, 226, smooth(t, A+4, A+4.6)); F.put(text("点線：計算で決まっている未来の軌道", 24, MU), 1550, 286, smooth(t, A+4, A+4.6))
def h_cl(F, t):
    a = smooth(t, B2+1.2, B2+1.8); tag(F, "古典論の予言", CT, a); g = graph(F, 1230, 130, 600, 250, a, top=.30); n = int((C_T <= t).sum())
    if n > 30: hist(g, C_X[C_T <= t], n, 2*AR, "#FFFFFF", .22)
    g.base(yt=()); curve(g, ph.n1, CR); curve(g, ph.n2, CT); k = smooth(t, B3+.2, B3+.9)
    if k: g.line(X, (ph.n1(X)+ph.n2(X)), INK, k, 6)
    F.put(math("N_1", 18, CR), 1320, 230, a); F.put(math("N_2", 18, CT), 1740, 230, a); F.put(math("N_1+N_2", 18), 1530, 108, k); F.put(text("スクリーン上の位置 x", 22, MU), 1530, 408, a)
    b = smooth(t, B3+2.6, B3+3.2); F.card(1180, 470, 690, 170, b); F.put(math(r"N_{12}(x)=N_1(x)+N_2(x)\ \geq\ N_1(x)", 21), 1525, 525, b); F.put(text("すべての位置 x で成り立つはず", 28, YE), 1525, 598, b)
def h_hi(F, t):
    a = smooth(t, B4+.2, B4+.7); tag(F, "実際の結果（量子力学の確率に従うシミュレーション）", "#5AA9FF", a); n = int((Q_T <= t).sum()); e = 1-smooth(t, B5-.4, B5); F.put(text(f"着弾数　{n}", 44, INK, True), 92, 165, a*e, "l")
    b = smooth(t, B5+1.4, B5+2)
    if b:
        g = graph(F, 1230, 130, 600, 270, b, 4.2, .42); g.base(yt=()); curve(g, lambda x: ph.n1(x)+ph.n2(x), INK, 3, (12, 9), 4.2); curve(g, ph.n1, CR, 4, x0=4.2); curve(g, ph.n12, YE, 5.5, x0=4.2); g.F.seg(float(g.X(ph.XD)), g.y, float(g.X(ph.XD)), g.y+g.h, BAD, b, 3)
        F.put(math("N_{12}", 18, YE), 1450, 150, b); F.put(math("N_1", 18, CR), 1290, 330, b); F.put(math("N_1+N_2", 15), 1690, 235, b)
        c = smooth(t, B5+3.4, B5+4); F.card(1180, 480, 690, 190, c); F.put(math(r"\dfrac{N_{12}}{N_1}\approx %.2f\ <\ 1" % (ph.n12(ph.XD)/ph.n1(ph.XD)), 24), 1525, 545, c); F.put(text("赤い線の位置で、不等式が破れている", 28, BAD, True), 1525, 632, c)
def h_wv(F, t):
    a = smooth(t, B6+.6, B6+1.2); F.put(text("高さ：波動関数の大きさ |ψ|　明暗：波の位相", 26, MU), 92, 80, a, "l"); b = smooth(t, B6+3.6, B6+4.2); F.card(1230, 70, 630, 250, b); F.put(math(r"\psi=\psi_1+\psi_2", 28), 1545, 125, b); F.put(math(r"N_{12}\,\propto\,|\psi_1+\psi_2|^2\ \neq\ |\psi_1|^2+|\psi_2|^2", 20, YE), 1545, 200, smooth(t, B6+5, B6+5.6)); F.put(text("前後の広がりは、見やすさのため固定", 22, MU), 1545, 280, b)
def h_st(F, t):
    a = smooth(t, B7+.4, B7+1); F.card(990, 60, 880, 130, a); F.put(math(r"|\psi_1+\psi_2|^2=|\psi_1|^2+|\psi_2|^2+2\,\mathrm{Re}(\psi_1^{*}\psi_2)", 22), 1430, 125, a); b = smooth(t, B7+3.4, B7+4); F.card(1310, 220, 560, 190, b); F.put(math(r"\Delta x\approx\dfrac{\lambda D}{d},\quad \lambda=\dfrac{h}{p}", 23, YE), 1590, 285, b); F.put(text("縞の間隔（D：距離　d：穴の間隔）", 25, MU), 1590, 375, b)
def h_at(F, t):
    a = smooth(t, C2+1.6, C2+2.2); F.card(60, 70, 640, 300, a); F.put(math(r"F_z=\mu_z\,\dfrac{\partial B_z}{\partial z}", 26), 380, 140, a); F.put(math(r"z_{\mathrm{exit}}=\dfrac{\mu_z}{2M}\,\dfrac{\partial B_z}{\partial z}\left(\dfrac{L}{v}\right)^2", 21, YE), 380, 262, smooth(t, C2+3.2, C2+3.8)); F.put(text("色：縦成分 μz（青＝上　橙＝下）", 24, MU), 380, 344, a)
def zpdf(F, a, z, n, col, title):
    g = Graph(F, 150, 470, 500, 230, (-1.45, 1.45), (0, 1.25), a); F.card(60, 400, 660, 370, a); F.put(text(title, 26, INK, True), 390, 434, a); h, e = np.histogram(z/ph.ZMAX, 48, (-1.45, 1.45)); m = max(h.max(), 1)
    for v, l in zip(h, e): F.rect(float(g.X(l))+1, g.y+g.h-g.h*.8*v/(np.mean(h[10:38]) if col == CT else m), g.w/48-2, g.h*.8*v/(np.mean(h[10:38]) if col == CT else m), col, .75*a)
    g.base(((-1, "−μ"), (0, "0"), (1, "+μ")), ())
def h_bd(F, t):
    a = smooth(t, C3+.2, C3+.8); tag(F, "古典論の予言", CT, a); b = smooth(t, C3+1.6, C3+2.2); F.card(60, 135, 660, 245, b); F.put(math(r"\mu_z=\mu\cos\theta,\quad \dfrac{d\Omega}{4\pi}=\dfrac{1}{2}\,d(\cos\theta)", 20), 390, 200, b); F.put(math(r"\Rightarrow\ P(\mu_z)=\dfrac{1}{2\mu}\quad(|\mu_z|\leq\mu)", 21, YE), 390, 312, smooth(t, C3+3, C3+3.6))
    k = M_T <= t
    if k.sum() > 40: zpdf(F, smooth(t, C3+3.6, C3+4.2), (ph.ZMAX*M_C+M_N)[k], k.sum(), CT, "縦成分の分布：一様")
def h_tw(F, t):
    a = smooth(t, C4+.2, C4+.6); tag(F, "実際の結果（量子力学の確率に従うシミュレーション）", "#5AA9FF", a); b = smooth(t, C4+1.6, C4+2.2); F.card(60, 135, 660, 245, b); F.put(math(r"\mu_z=+\mu_B\ \ \mathrm{or}\ \ -\mu_B", 25, YE), 390, 195, b); F.put(text(f"実物の規模：磁石の出口で ±{ph.ZREAL*1e3:.2f} mm\n（勾配 1000 T/m, L = 3.5 cm, v = 540 m/s）", 25, MU), 390, 310, b); k = M_TQ <= t
    if k.sum() > 40: zpdf(F, b, (ph.ZMAX*M_Q+M_N)[k], k.sum(), "#5AA9FF", "縦成分の分布：二つだけ")
def h_sq(F, t):
    D2 = T["d2"]; F.card(60, 60, 470, 330, smooth(t, D1+2.2, D1+2.8))
    for i, (s, r, col, u) in enumerate((("① 縦の磁場", "上だけを通す", CR, D1+2.6), ("② 横の磁場", "右 1/2　左 1/2", "#59FF8C", D1+6), ("③ 縦の磁場", "上 1/2　下 1/2", YE, D2+4.4))): a = smooth(t, u, u+.5); F.rect(84, 88+i*98, 7, 76, col, a, 3); F.put(text(s, 30, INK, True), 110, 110+i*98, a, "l"); F.put(text(r, 28, col), 110, 150+i*98, a, "l")
    a = smooth(t, D2+3.2, D2+3.8); F.card(1290, 60, 570, 130, a); F.put(text("値が保存されていれば\n③は「上」が 100% のはず", 32, BAD, True), 1575, 126, a)
def h_wd(F, t):
    a = smooth(t, D3+.8, D3+1.4); F.card(60, 60, 830, 330, a); F.put(math(r"|{\uparrow}_z\rangle=\dfrac{1}{\sqrt{2}}\left(|{\uparrow}_x\rangle+|{\downarrow}_x\rangle\right)", 24), 475, 130, a); F.put(math(r"|\langle{\uparrow}_z|{\uparrow}_x\rangle|^2=|\langle{\downarrow}_z|{\uparrow}_x\rangle|^2=\dfrac{1}{2}", 21, YE), 475, 236, smooth(t, D3+3.2, D3+3.8)); F.put(math(r"[S_x,\,S_z]=-i\hbar S_y\neq 0", 21), 475, 336, smooth(t, D3+5, D3+5.6))
def h_e1(F, t):
    for u, v, s in ((E1, e1a, "一本の軌道"), (e1a, e1b, "足し算の確率"), (e1b, E2-.4, "連続的な磁石の向き")):
        a = smooth(t, u+.1, u+.4)*(1-smooth(t, v-.2, v)); el = text(s, 84, INK, True); F.put(el, W/2, 200, a); k = smooth(t, u+1.0, u+1.35)
        if a and k: F.seg(W/2-el.width/2-20, 205, W/2-el.width/2-20+(el.width+40)*k, 205, BAD, a, 12)
def h_e2(F, t):
    a = smooth(t, E2+1.4, E2+2)*(1-smooth(t, END-4.7, END-4.2)); F.put(math(r"|\psi\rangle=\sum_n c_n\,|n\rangle,\qquad P_n=|c_n|^2", 32), W/2, 190, a); e = smooth(t, END-4.4, END-3.8); F.rect(0, 0, W, H, "#05070F", .8*e); F.put(text("実験が、古典力学の前提を壊した", 68, INK, True), W/2, 400, e)
    F.put(text("音声　VOICEVOX:玄野武宏\n着弾点は実測データではなく、量子力学（または古典論）の確率に従う乱数。装置の縮尺は実物と異なる。\n二重スリットは近軸近似、磁石の中では強い縦磁場による歳差で横向きの力が平均して消えるとした。", 26, MU), W/2, 620, e)


def nohud(F, t): pass
SHOTS = [(0, m_ball, c_ball, h_ball), (A2-.3, lambda t: m_hits(t+200, False), c_a2a, nohud), (m2, lambda t: m_two(t+200), c_a2b, nohud), (B1-.5, m_b1, c_b1, nohud), (B2-.3, m_classic, c_cl, h_cl), (B4-.3, m_hits, c_hi, h_hi),
         (B6-.3, m_wave(YC, 2.0), c_wv, h_wv), (B7-.3, m_wave(lambda t: 4., 60.), c_st, h_st), (C1-.3, m_atoms, c_at, h_at), (C3-.3, m_band, c_bd, h_bd), (C4-.3, m_two, c_tw, h_tw), (D1-.5, m_seq, c_seq, h_sq), (D3-.4, m_seq, c_wd, h_wd),
         (E1-.3, lambda t: m_ball(t-E1+5), lambda t: c_ball(t-E1+5), h_e1), (e1a, lambda t: m_hits(t+200, False), c_e1b, h_e1), (e1b, lambda t: m_two(t+200), c_e1c, h_e1), (E2-.3, m_wave(lambda t: 4., 60., True), c_e2, h_e2)]


@lru_cache(4)
def sub(s):
    from PIL import ImageFilter
    a = text(s, 38).getchannel("A"); b = Image.new("L", (a.width+60, a.height+60)); b.paste(a, (30, 30)); return tint(b.filter(ImageFilter.GaussianBlur(7)).point(lambda v: min(255, v*3)), "#04060C"), text(s, 38)
def shot(t): return max(k for k, s in enumerate(SHOTS) if s[0] <= t)


def frame(t):
    i = shot(t); s, mk, c, h = SHOTS[i]; sh = min(SH, max(t-s, 1e-3))
    def make(u): S = mk(u); S.flash += .10*np.exp(-(u-s)*18)*(i > 0); return S
    im, _ = E.render(make, c, t, sh); F = Frame(im); h(F, t); im = F.done()
    for k, st in T.items():
        if st-.05 <= t < st+DUR[k]+GAP-.1:
            for el in sub(SUBS[k]): im.paste(el, (int(W/2-el.width/2), int(985-el.height/2)), el)
    v = smooth(t, 0, .4)*(1-smooth(t, END-.7, END-.05)); return Image.eval(im, lambda p: int(p*v)) if v < 1 else im


if __name__ == "__main__":
    if sys.argv[1] == "still":
        import time
        ims = []
        for s in sys.argv[3:]:
            k, d = s.split("+"); t0 = time.time(); ims.append(frame((END if k == "END" else T[k])+float(d))); print(s, f"{(time.time()-t0)*1000:.0f}ms", flush=True)
        S = Image.new("RGB", (960*2, 540*-(-len(ims)//2)))
        for i, im in enumerate(ims): S.paste(im.resize((960, 540), Image.LANCZOS), (i % 2*960, i//2*540))
        S.save(sys.argv[2])
    else:
        i, n = int(sys.argv[2]), int(sys.argv[3]); K = int(END*FPS); a, b = K*i//n, K*(i+1)//n
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                              "-preset", "fast", "-crf", "21", "-threads", "1", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k/FPS).tobytes())
        p.stdin.close(); raise SystemExit(p.wait())
