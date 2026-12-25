"""時刻 t のコマを描く。使い方:
  python render.py still out.png a1+3 b2+4 ...   一覧画像
  python render.py chunk i N out.mp4             全体を N 分割した i 番目
"""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path.append(str(HERE.parent/"classical_breakdown"))
import numpy as np
from PIL import Image, ImageFilter
from scipy.interpolate import PchipInterpolator
import engine as E, physics as P
from hud import *
from script import SCRIPT

FPS = 30; SH = .75/FPS; DUR = json.loads((HERE/"build/durations.json").read_text()); LINES = SCRIPT["all"]; SUBS = {k: s for k, s, _ in LINES}
GAP, T, t = .5, {}, 3.6
for k, *_ in LINES: t += .7 if k[1] == "1" and k != "a1" else 0; T[k] = t; t += DUR[k]+GAP
END = t+5.
rng = np.random.default_rng(11); U = 2.4; A = np.array
WH, BL, OR, GR, PK, YL, RD = (.9, .95, 1.), (.25, .58, 1.), (1., .50, .16), (.30, 1., .52), (1., .36, .70), (1., .80, .28), (1., .25, .25)
HX = {"BL": "#5AA9FF", "OR": "#FF9A4D", "GR": "#59FF9C", "PK": "#FF7AB8", "YE": YE}; EC = (GR, YL, PK); EH = (HX["GR"], YE, HX["PK"]); AX = np.eye(3)
DUST = rng.random((1500, 3)); pch = lambda *k: (lambda f: lambda t: f(np.clip(t, k[0][0], k[-1][0])))(PchipInterpolator(*zip(*k)))
unit = lambda v: np.asarray(v, float)/np.linalg.norm(v); I3 = np.eye(3); Hs = lambda s: (1-s)*I3+s*P.HM


# ---------- カメラ ----------
def orb(*k):
    """(時刻, 方位[度], 仰角, 距離, 注視点, 傾き, 画角, 横ずらし) を滑らかに結ぶ。横ずらしが正なら対象は画面の左に寄る。"""
    f = pch(*[(q[0], [q[1], q[2], q[3], *q[4], *(tuple(q[5:])+(0, 60, 0)[len(q)-5:])]) for q in k])
    def g(u):
        v = f(u); a, e = np.radians(v[:2]); c = v[3:6]; d = A([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]); r = np.cross(-d, [0, 0, 1]); r /= np.linalg.norm(r); up = np.cross(r, -d); w = np.radians(v[6])
        return c+d*v[2], c+r*v[8]*v[2], up*np.cos(w)+r*np.sin(w), v[7]
    return g
def path(*k):
    f = pch(*[(q[0], [*q[1], *q[2], *(tuple(q[3:])+(0, 70)[len(q)-3:])]) for q in k])
    def g(u): v = f(u); d = unit(v[3:6]-v[:3]); r = unit(np.cross(d, [0, 0, 1])); w = np.radians(v[6]); return v[:3], v[3:6], np.cross(r, d)*np.cos(w)+r*np.sin(w), v[7]
    return g
def shake(c, *ts, amp=.10):
    def g(u): e, *r = c(u); q = sum(amp*np.exp(-6*(u-s)) for s in ts if u > s); return (e+q*A([np.sin(71*u), np.cos(59*u), np.cos(83*u)]), *r)
    return g


# ---------- 部品 ----------
CYL, CONE = E.lathe([(1, 0), (1, 1)], 24), E.lathe([(1e-4, 0), (1, 0), (1e-4, 1)], 28); QUAD = E.Mesh([[(-1, -1, 0), (1, -1, 0), (1, 1, 0)], [(-1, -1, 0), (1, 1, 0), (-1, 1, 0)]]); CUBE = E.box(-.5, .5, -.5, .5, 0, 1); CELL = E.box(-1.2, 1.2, -1.2, 1.2, -1.2, 1.2)[1]
def vec(S, a, b, col, r=.05, emi=.45, alpha=1., glow=.35):
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b-a)
    if L < .02: return
    h = min(.36, .45*L); M = E.place(a, b-a); N = M.copy(); M[:3, :2] *= r; M[:3, 2] *= L-h; N[:3, :2] *= 2.7*r; N[:3, 2] *= h; N[:3, 3] = b-(b-a)/L*h; c = A(col)*.6
    S.mesh(CYL, M, c, A(col)*.5, alpha, emi, .1); S.mesh(CONE, N, c, A(col)*.5, alpha, emi, .1)
    if glow: S.seg(a, b, col, glow*alpha, -r*1.3)
def poly(S, p, col, i=1., w=.02): S.seg(p[:-1], p[1:], col, i, -w)
def line(S, a, b, col, i=.3, w=.016, n=16):
    """長い直線。描画側は長い線分ほど暗くするので、短く分けて一様な明るさにする。"""
    a, b = np.atleast_2d(A(a, float)), np.atleast_2d(A(b, float)); q = np.linspace(0, 1, n+1)[:, None, None]; p = a+(b-a)*q; S.seg(p[:-1].reshape(-1, 3), p[1:].reshape(-1, 3), col, i, -w)
def dash(S, a, b, col, i=.8, w=.018, n=14): q = np.linspace(0, 1, 2*n)[:, None]; p = A(a)+(A(b)-A(a))*q; S.seg(p[::2], p[1::2], col, i, -w)
def ball(S, p, r, col, emi=.5, alpha=1.): S.mesh(E.BALL, E.place(p, s=r), A(col)*.6, A(col)*.6, alpha, emi, .1)
def ring(S, c, n, r, col, i=1., w=.03, m=60): M = E.place(c, n); a = np.linspace(0, 2*PI, m+1); poly(S, (np.c_[np.cos(a)*r, np.sin(a)*r, 0*a]@M[:3, :3].T)+c, col, i, w)
def axes(S, a=1., L=1.25, V=AX, cols=((.45, .55, .75),)*3, w=.016, neg=.35):
    for v, c in zip(V, cols): line(S, -v*U*L*neg, v*U*L, c, .30*a, w); S.seg(v*U*L, v*U*L, c, 1.6*a, -.045)
def lattice(S, M, i=.3, n=2, col=(.25, .5, 1.)):
    g = np.arange(-n, n+1.); p, q = [z.ravel() for z in np.meshgrid(g, g)]
    for k in range(3): a = np.insert(np.c_[p, q], k, -n, 1); b = np.insert(np.c_[p, q], k, n, 1); line(S, a@M.T*U*.8, b@M.T*U*.8, col, i, .012, 20)
def plane(S, c, n, size, col, i=.5, alpha=.07, m=4):
    M = E.place(c, n); R = M[:3, :3]*size; g = np.linspace(-1, 1, m+1); z = 0*g; f = lambda x, y: np.c_[x, y, z]@R.T+c; e = lambda k: np.where(abs(abs(g)-1) < 1e-6, 1., .28)*k
    S.seg(f(g, z-1), f(g, z+1), col, e(i), -.02); S.seg(f(z-1, g), f(z+1, g), col, e(i), -.02); M[:3, :3] = R; S.mesh(QUAD, M, A(col)*.5, A(col)*.2, alpha, .8, 0.)
def dust(S, eye, L=34., i=.5):
    p = (DUST*L-eye) % L+eye-L/2; d = np.linalg.norm(p-eye, axis=1); S.seg(p, p, (.45, .65, 1.), i*np.clip((d-2)/3, 0, 1)*np.clip((17-d)/5, 0, 1), .015)
def space(z=-3.4): S = E.Scene(); S.grid = (z, (.10, .32, .75), .55); return S


# ---------- 数式の部品 ----------
def proj(VP, p): q = VP@np.r_[p, 1.]; return None if q[3] < .1 else ((q[0]/q[3]*.5+.5)*W, (.5-q[1]/q[3]*.5)*H)
def lab(F, VP, p, el, a=1., dx=0, dy=-34):
    s = proj(VP, p)
    if s and a > .01 and 20 < s[0] < W-20 and 20 < s[1] < H-20: F.rect(s[0]+dx-el.width/2-8, s[1]+dy-el.height/2+2, el.width+16, el.height-4, "#05070F", .45*a, 8); F.put(el, s[0]+dx, s[1]+dy, a)
def panel(F, y, rows, side="r", gap=20, x=None):
    """rows: (部品, 濃さ)。幅と高さは中身に合わせる。"""
    w = max(e.width for e, _ in rows)+72; h = sum(e.height for e, _ in rows)+gap*(len(rows)-1)+48; x = (W-50-w if side == "r" else 50) if x is None else x; F.card(x, y, w, h, max(a for _, a in rows)); y += 24
    for e, a in rows: F.put(e, x+w/2, y+e.height/2, a); y += e.height+gap
@lru_cache(64)
def mat(rows, cols, size=34, cw=120):
    """rows: 文字の行列, cols: 列ごとの色"""
    n, m = len(rows), len(rows[0]); lh = int(size*1.75); w, h = cw*m+44, lh*n+16; im = Image.new("RGBA", (w, h)); d = ImageDraw.Draw(im)
    for x, k in ((4, 1), (w-5, -1)): d.line([(x+14*k, 4), (x, 4), (x, h-5), (x+14*k, h-5)], INK, 4)
    for i, r in enumerate(rows):
        for j, s in enumerate(r): e = math(s, size*.62, cols[j]) if "$" not in s else text(s.strip("$"), size, cols[j]); im.alpha_composite(e, (int(22+cw*(j+.5)-e.width/2), int(8+lh*(i+.5)-e.height/2)))
    return im
def row(*els, gap=16):
    w, h = sum(e.width for e in els)+gap*(len(els)-1), max(e.height for e in els); im = Image.new("RGBA", (w, h)); x = 0
    for e in els: im.alpha_composite(e, (x, (h-e.height)//2)); x += e.width+gap
    return im
ket = lambda s, col=INK, z=19: math(r"|%s\rangle" % s, z, col); 
@lru_cache(128)
def note(s, size=25, col=MU, bold=False): q = s.split("$"); return text(s, size, col, bold) if len(q) < 2 else row(*[math(e, size*.66, col) if i % 2 else text(e, size, col, bold) for i, e in enumerate(q) if e], gap=5)
sm = smooth
CH = dict(a="1　状態と物理量", b="2　ベクトル空間", c="3　ベクトル空間上の演算子", d="4　固有値と固有ベクトル", e="5　物理量の測定", f="6　期待値と分散", g="7　内積と内積空間", h="8　双対ベクトル")


# ================= 場面 (u: その行が始まってからの秒数) =================
# ---- 冒頭・結び: 矢印の森を飛ぶ ----
FO = rng.uniform([-1, 0, -1], [1, 1, 1], (900, 3))*[17, 80, 10]; FO = FO[np.hypot(FO[:, 0], FO[:, 2]) > 2.0]; FD = FO*0+rng.normal(size=FO.shape); FD /= np.linalg.norm(FD, axis=1)[:, None]
def m_forest(u, v=17.):
    S = space(-6.); y = v*u; p = FO.copy(); p[:, 1] = (p[:, 1]-y+6) % 80+y-6; k = P.HM@FD.T; w = .5+.5*np.sin(1.3*u+FO[:, 0]*.4+FO[:, 1]*.15); d = (FD*(1-w[:, None])+k.T*w[:, None])*1.0; al = abs((FD*k.T).sum(1)/np.linalg.norm(k, axis=0)); c = np.where((al > .985)[:, None], YL, np.where((w > .5)[:, None], (.35, .5, 1.), BL))
    S.seg(p-d, p+d, c, .9, -.03); S.seg(p+d*.72, p+d, c, 1.6, -.075); S.rush = 1.6; return S
def c_forest(u, v=17.): e = A([1.2*np.sin(.6*u), v*u, .8*np.sin(.43*u)]); return e, A([1.6*np.sin(.6*u+.5), v*u+7, .8*np.sin(.43*u+.5)]), A([.35*np.sin(.5*u), 0, 1.]), 82
def h_title(F, u, VP): a = sm(u, .3, .8)*(1-sm(u, 2.9, 3.4)); F.rect(0, 0, W, H, "#05070F", .45*a); F.put(text("量子力学の言葉", 96, INK, True), W/2, 440, a); F.put(text("状態はベクトル、物理量は演算子", 42, MU), W/2, 570, a)

# ---- 1 状態と物理量 ----
BX = A([-3., 0, 3.]); tri = lambda x: 2*abs((x % 1)-.5)*2-1
def cells(S, i=1., hs=None, col=(.25, .55, 1.)):
    for j, x in enumerate(BX):
        M = np.eye(4); M[0, 3] = x; S.edges(CELL, col, i, .02, M=M)
        if hs is not None and hs[j] > .01: M = np.diag([1.1, 1.1, hs[j], 1.]); M[:3, 3] = [x, 0, -1.2]; S.mesh(CUBE[0], M, (.05, .28, .5), (.3, .7, 1.), .92, .5, .3); S.edges(CUBE[1], (.4, .85, 1.), 1., .02, M=M)
def bp(u): u = np.asarray(u, float); return np.stack([4.*tri(u/2.6), .55*np.sin(3.1*u), -.95+1.9*abs(np.sin(4.2*u))], -1)
def m_a1(u): S = space(-1.6); cells(S); p = bp(u); ball(S, p, .2, OR, 1.); S.seg(bp(u-SH), p, OR, 1., .16); poly(S, bp(np.linspace(u-1.3, u, 50)), OR, .6, .035); return S
def c_a1(u): p = bp(u); k = sm(u, 3.2, 5.5); o = orb((-.4, -160, 8, 4.5, (0, 0, 0), -12, 78), (3.4, -120, 14, 4.2, (0, 0, 0), 8, 76), (6.4, -80, 18, 10.5, (0, 0, 0), 0, 60), (9.5, -58, 22, 9.5, (0, 0, 0), 0, 60))(u); q = p*[.8, .3, .2]*(1-k); return o[0]+q, o[1]+q, o[2], o[3]
def h_a1(F, u, VP):
    for j, x in enumerate(BX): lab(F, VP, (x, 0, 1.2), text(f"箱{j+1}", 32, INK, True), sm(u, .6+.3*j, 1+.3*j))
    panel(F, 120, [(math(r"(\,x(t),\ p(t)\,)", 24, HX["OR"]), sm(u, 5, 5.6)), (note("古典力学の状態：位置と運動量"), sm(u, 5, 5.6))])
def m_a2(u):
    S = space(-1.6); g = [sm(u, .5+.45*j, 1.3+.45*j) for j in range(3)]; cells(S, 1., [2.1*c*k*(1+.05*np.sin(9*u+j)*np.exp(-u*.4)) for j, (c, k) in enumerate(zip(P.PSI, g))])
    if u < .8: q = rng.permutation(1); f = 1-u/.8; ball(S, bp(6), .2*max(f, .01), OR, 1.)
    n = 150; r = np.random.default_rng(5); a = r.random((n, 3)); ph = (a[:, 2]+u*.9) % 1; p = np.c_[BX[r.integers(0, 3, n)]+(a[:, 0]-.5)*1.1, (a[:, 1]-.5)*1.1, -1.2+ph*2.6]; S.seg(p-[0, 0, .10], p, (.4, .85, 1.), .8*np.sin(PI*ph), .016); return S
c_a2 = orb((-.3, -178, 10, 9, (0, 0, 0), -12, 66, .0), (2.2, -112, 9, 7.6, (0, 0, -.1), 5, 64, .06), (5, -72, 20, 9., (0, 0, 0), 0, 62, .16), (8.2, -48, 30, 9.6, (0, 0, 0), -3, 62, .16))
def h_a2(F, u, VP):
    for j, x in enumerate(BX): lab(F, VP, (x, 0, 1.25), math((r"c_1=\frac{2}{3}", r"c_2=\frac{2}{3}", r"c_3=\frac{1}{3}")[j], 21), sm(u, .9+.45*j, 1.5+.45*j), 0, -46)
    a = sm(u, 3.2, 3.8); panel(F, 120, [(math(r"|\psi\rangle=c_1|1\rangle+c_2|2\rangle+c_3|3\rangle", 24, YE), a), (note(r"$|n\rangle$ ：電子が箱 $n$ にいる状態"), a), (note("係数は一般に複素数（図は実数の場合）"), sm(u, 4.2, 4.8))])
LV = lambda j: 2.2+2.6*P.EN[j]
def m_a3(u):
    S = space(-1.6); cells(S, .9, 2.1*P.PSI); x = -4.6+9.2*sm(u, .2, 2.4)
    if u < 2.6: plane(S, A([x, 0, .1]), A([1., 0, 0]), 1.7, OR, 1.3, .14, 6)
    for j in range(3):
        k = sm(u, 2.5+.45*j, 2.8+.45*j)
        if k: z = LV(j); c = [(-4.6, -1.6, z), (4.6, -1.6, z), (4.6, 1.6, z), (-4.6, 1.6, z), (-4.6, -1.6, z)]; poly(S, A(c), EC[j], 1.4*k, .045); plane(S, A([0, 0, z]), A([0, 0, 1.]), 1.6, EC[j], .3*k, .1*k, 4); q = np.linspace(-4.6, 4.6, 24); f = (q+u*3) % 9.2-4.6; S.seg(np.c_[f, 0*f-1.6, 0*f+z], np.c_[f+.3, 0*f-1.6, 0*f+z], EC[j], 1.2*k, .03)
    return S
c_a3 = path((-.3, (-6.5, -5.5, .8), (0, 0, 0), 8, 72), (2.2, (1.5, -7, .7), (2, 0, .2), -4, 70), (3.4, (4.8, -7, 3.6), (.6, 0, 3.4), 0, 68), (6.4, (7.2, -8, 6.6), (2, 0, 3.6), 6, 64))
def h_a3(F, u, VP):
    x = -4.6+9.2*sm(u, .2, 2.4)
    for j in range(3): lab(F, VP, (BX[j], 0, 1.3), text(f"位置 {j+1}", 34, HX["OR"], True), float(x > BX[j])*(1-sm(u, 2.5, 3))); lab(F, VP, (-4.6, -1.6, LV(j)), text(f"{P.EN[j]:.2f}", 36, EH[j], True), sm(u, 2.6+.45*j, 2.9+.45*j), -56, 0)
    a = sm(u, 3.6, 4.2); panel(F, 120, [(text("位置　　　1,  2,  3", 32, HX["OR"]), a), (text("エネルギー　0.29,  1.00,  1.71", 32, YE), a), (note(r"測って得られる数値（エネルギーの単位は $E_0$ ）"), a)])

# ---- 2 ベクトル空間 ----
def m_b1(u):
    S = space(); k = sm(u, .2, 2.); axes(S, k)
    for j in range(3):
        c = P.PSI[j]; ps = A([BX[j], 0, -1.2])*(1-k); d = unit(AX[j]*k+A([0, 0, 1.])*(1-k)+[0, 0, 1e-3]); q = sm(u, 2.4+.3*j, 2.9+.3*j); ps = ps+U*q*(P.PSI*(np.arange(3) < j)); vec(S, ps, ps+d*c*U, (BL, GR, OR)[j], .05+.12*(1-k))
        M = np.eye(4); M[0, 3] = BX[j]
        if k < 1: S.edges(CELL, (.25, .55, 1.), 1-k, .02, M=M)
    q = sm(u, 3.4, 3.8)
    if q: vec(S, (0, 0, 0), P.PSI*U*q, WH, .075, .7, glow=.8)
    v = u-3.8
    if v > 0: ring(S, P.PSI*U, P.PSI, 2.2*v**.6, WH, 1.6*np.exp(-3*v), .03)
    return S
c_b1 = shake(orb((-.3, -95, 12, 9, (0, 0, 0), 0, 64), (1.8, -40, 24, 7.5, (.4, .4, .4), 0, 62, .08), (3.6, -22, 24, 6., (.7, .7, .5), 0, 60, .14), (6.8, -62, 26, 5.8, (.8, .8, .5), 0, 60, .18)), 3.8)
def axl(F, VP, a, L=1.25, names="123", V=AX, cols=(INK,)*3):
    for v, n, c in zip(V, names, cols): lab(F, VP, v*U*L, ket(n, c), a, 0, -30)
def h_b1(F, u, VP): axl(F, VP, sm(u, 1.6, 2.2)); a = sm(u, 3.9, 4.4); lab(F, VP, P.PSI*U, ket(r"\psi", INK, 24), a, 30, -36); panel(F, 120, [(row(math(r"|\psi\rangle\ =", 24), mat(((r"2/3",), (r"2/3",), (r"1/3",)), (YE,))), a), (note("縦に並べた三つの数＝矢印の座標"), a)])
V2 = A([-.35, .55, .75]); ab = lambda u: (pch((0, 1), (1.6, 1), (3, 1.45), (4.6, .35), (6, -.5), (8, .8))(u), pch((0, 1), (1.6, 1), (3, .5), (4.6, 1.3), (6, .9), (8, 1.1))(u))
def m_b2(u):
    S = space(); axes(S, .8); a, b = map(float, ab(u)); p, q = P.PSI*U*a, V2*U*b; k = sm(u, .5, 1.1); vec(S, (0, 0, 0), p, BL); vec(S, (0, 0, 0), q, OR); dash(S, p, p+q*k, OR); dash(S, q, q+p*k, BL)
    if k: vec(S, (0, 0, 0), (p+q)*k, WH, .075, .7, glow=.8)
    tt = np.linspace(max(0, u-2.2), u, 60); aa, bb = ab(tt); poly(S, (P.PSI*U)[None]*aa[:, None]+(V2*U)[None]*bb[:, None], YL, .9*(u > 1.1), .03); return S
c_b2 = orb((-.3, 70, 8, 5, (.3, .8, .8), 14, 72), (2, 10, 18, 6., (.4, 1., 1.), 0, 62, .14), (7.6, -60, 30, 6.4, (.3, 1., 1.), 0, 62, .16))
def h_b2(F, u, VP): a, b = map(float, ab(u)); axl(F, VP, .7); lab(F, VP, P.PSI*U*a, math(r"\alpha|\psi\rangle", 20, HX["BL"]), 1, 30, -30); lab(F, VP, V2*U*b, math(r"\beta|\varphi\rangle", 20, HX["OR"]), 1, -40, -26); z = sm(u, 1.2, 1.8); panel(F, 120, [(math(r"\alpha|\psi\rangle+\beta|\varphi\rangle\ \in\ V", 27, YE), z), (text(f"α = {a:+.2f}　　β = {b:+.2f}", 32), z), (note("和と定数倍で閉じ、八つの公理を満たす集合"), sm(u, 4.2, 4.8))])
ST = ((0, 3), (1.0, 6), (1.7, 12), (2.4, 24), (3.1, 48), (3.8, 96)); LB = 30.
def m_b3(u):
    S = space(-1.6); i = max(j for j, s in enumerate(ST) if s[0] <= max(u, 0)); n = ST[i][1]; v = max(u, 0)-ST[i][0]; x = (np.arange(n)+.5)/n; h = P.wave(x)*1.35
    for a, z in zip(x, h):
        z = z if abs(z) > .02 else .02; M = np.diag([2., LB/n*(.96 if n < 40 else 1.), z*(1+.25*np.exp(-6*v)*np.sin(22*v)), 1.]); M[1, 3] = a*LB; S.mesh(CUBE[0], M, (.05, .26, .55) if z > 0 else (.42, .16, .05), (.3, .6, 1.) if z > 0 else (1., .5, .2), 1., .10, .2)
        if n < 60: S.edges(CUBE[1], (.35, .75, 1.) if z > 0 else (1., .6, .3), .9, .016, M=M)
    q = np.linspace(0, 1, 400); k = sm(u, 3.6, 4.6)
    if k: [poly(S, np.c_[0*q+s, q*LB, P.wave(q)*1.35+.03], WH, 1.5*k, .035) for s in (-1., 1.)]
    S.flash = .10*np.exp(-9*v)*(i > 0); return S
c_b3 = path((-.3, (-9, -9, 5.), (0, 8, 0), 8, 76), (1.4, (-6.5, 1, 4.), (0, 13, 0), -6, 76), (3.4, (1., 13, 4.6), (0, 25, 0), 8, 78), (5.2, (9, 22, 6.), (0, 16, .2), 0, 68), (8.2, (15, 17, 7.5), (2.2, 15, .6), 0, 62))
def h_b3(F, u, VP):
    n = max(s for s in ST if s[0] <= max(u, 0))[1]; F.put(text(f"箱の数＝次元　{n}" if u < 4.2 else "箱の数＝次元　→ ∞", 44, INK, True), 92, 175, 1, "l"); a = sm(u, 4.4, 5)
    panel(F, 120, [(math(r"c_j=\psi(x_j)\sqrt{\Delta x}", 23), a), (math(r"\sum_j|c_j|^2\ \to\ \int|\psi(x)|^2dx=1", 23, YE), a), (note("無限次元では、収束の条件（完備性）も必要"), sm(u, 5.4, 6))])

# ---- 3 演算子 ----
GV = A([unit(v) for v in ([2, 2, 1], [-.3, .5, .9], [.9, -.5, .4], [.1, .9, -.4], [.6, -.2, .9], [-.7, .5, .6])]); GY = lambda u: 10.*(u-2.5)
def m_c1(u):
    S = space(-3.); y0 = GY(u)
    for q, c in ((2.6, BL), (2.4, WH), (2.2, OR)): ring(S, A([0, 0, 0.]), A([0, 1., 0]), q, c, 1.5, .05, 6)
    for k in range(6): a = np.linspace(0, 2*PI, 7)[k]+u; S.seg((2.7*np.cos(a), 0, 2.7*np.sin(a)), (3.2*np.cos(a), 0, 3.2*np.sin(a)), WH, 1., -.06)
    for k in range(-14, 4):
        y = y0+4.2*k; v = GV[k % 6]; q = sm(y, -.5, .5); w = Hs(q)@v*U*.62; c = A(BL)*(1-q)+A(OR)*q; o = A([0, y, 0])-w/2
        if -38 < y < 32: vec(S, o, o+w, c, .07, .6, glow=.6); S.seg(o+w-[0, 1.2, 0], o+w, c, .5, .05)
        if 0 < y < 5: ring(S, A([0, 0, 0.]), A([0, 1., 0]), 2.4+y*.5, OR, 1.2*np.exp(-y), .03, 6)
    S.rush = 1.5*(u < 3.6); return S
def c_c1(u): y = GY(min(u, 9)); k = sm(u, 2.9, 5.); a = A([-1.5, y-5.4, 1.3]); b = A([5.6+.25*u, 4.5-.5*u, 1.6]); return a*(1-k)+b*k, A([.2, y+2, .1])*(1-k)+A([.9, .8, -.1])*k, A([.2*np.sin(1.2*u), 0, 1.]), 72
def h_c1(F, u, VP): lab(F, VP, (0, 0, 2.6), math(r"\hat{H}", 30, YE), 1, 0, -40); a = sm(u, 2.4, 3); panel(F, 120, [(math(r"\hat{H}:\ |\psi\rangle\ \mapsto\ \hat{H}|\psi\rangle", 27, YE), a), (note("青：入る矢印　橙：出てくる矢印"), a)])
osc = lambda *k: pch(*k)
S2 = osc((0, 0), (.8, 0), (2., 1), (3., 1), (3.8, 0), (4.4, 0), (5.4, 1), (9, 1))
def m_c2(u):
    S = space(-4.2); s = float(S2(u)); M = Hs(s); lattice(S, M, .13); f = lambda v: M@v*U; p, q = f(P.PSI), f(V2); vec(S, (0, 0, 0), p, BL); vec(S, (0, 0, 0), q, OR); dash(S, p, p+q, OR); dash(S, q, p+q, BL); vec(S, (0, 0, 0), p+q, WH, .075, .7, glow=.8); return S
c_c2 = orb((-.3, -150, 14, 3.5, (.3, .6, .6), 20, 80), (1.6, -100, 26, 5.8, (.3, .7, .7), 0, 64, .16), (7, -30, 38, 6.2, (.3, .6, .7), 0, 62, .18))
def h_c2(F, u, VP): a = sm(u, 1.6, 2.2); panel(F, 120, [(math(r"\hat{H}\left(\alpha|\psi\rangle+\beta|\varphi\rangle\right)", 25), a), (math(r"=\ \alpha\,\hat{H}|\psi\rangle+\beta\,\hat{H}|\varphi\rangle", 25, YE), sm(u, 3, 3.6)), (note("平行四辺形は、平行四辺形のまま"), sm(u, 3.8, 4.4))])
S3 = lambda j, u: sm(u, 1.4+.9*j, 2.1+.9*j); C3 = (BL, GR, OR); HC = (HX["BL"], HX["GR"], HX["OR"])
def m_c3(u):
    S = space(-4.2); M = np.stack([Hs(S3(j, u))[:, j] for j in range(3)], 1); axes(S, .6); lattice(S, M, .08)
    for j in range(3): vec(S, (0, 0, 0), M[:, j]*U*1.05, C3[j], .07, .6, glow=.6); dash(S, (0, 0, 0), AX[j]*U*1.05, C3[j], .5); tt = np.linspace(0, S3(j, u), 20)[:, None]; poly(S, (AX[j]*(1-tt)+P.HM[:, j]*tt)*U*1.05, C3[j], 1.2, .03)
    return S
c_c3 = orb((-.3, -40, 50, 11, (0, 0, .5), 0, 66), (1.4, 10, 28, 6.8, (.4, .4, .6), 6, 62, .1), (4.2, 48, 24, 6.8, (.4, .4, .6), 0, 60, .18), (8, 95, 18, 6.4, (.4, .3, .6), -4, 60, .18))
def h_c3(F, u, VP):
    a = sm(u, 1.2, 1.8); axl(F, VP, .8, 1.3, cols=HC); z = lambda j, s: s if S3(j, u) > .5 else "$・$"; R = (("1", r"-\frac{1}{2}", "0"), (r"-\frac{1}{2}", "1", r"-\frac{1}{2}"), ("0", r"-\frac{1}{2}", "1")); m = mat(tuple(tuple(z(j, r[j]) for j in range(3)) for r in R), HC); panel(F, 120, [(row(math(r"\hat{H}\ =", 26), m), a), (note(r"第 $n$ 列＝ $|n\rangle$ の行き先（単位 $E_0$ ）"), a), (note("−1/2 は、隣の箱へ移る効果を表す"), sm(u, 4.6, 5.2))])

# ---- 4 固有値と固有ベクトル ----
_g = np.arange(900)+.5; SP = np.c_[np.sqrt(1-(1-2*_g/900)**2)*np.cos(PI*(1+5**.5)*_g), np.sqrt(1-(1-2*_g/900)**2)*np.sin(PI*(1+5**.5)*_g), 1-2*_g/900]; SH_ = SP@P.HM; AL = (SP*SH_).sum(1)/np.linalg.norm(SH_, axis=1); ALC = np.where((AL > .992)[:, None], YL, A(BL)*(AL[:, None]**2)+A((.55, .15, 1.))*(1-AL[:, None]**2))
D1 = osc((-.5, 0), (.7, 0), (1.5, 1), (2.3, 1), (3., 0), (3.5, 0), (4.3, 1), (30, 1))
def swarm(S, s, s0, hl=0.):
    p, q = [(SP*(1-k)+SH_*k)*U for k in (s0, s)]; d = q*.80; f = 1-hl*(AL < .992)*.85; S.seg(d, q, ALC, .30*f, -.018); S.seg(p, q, ALC, .75*f, .045); M = np.eye(4); M[:3, :3] = Hs(s)*U*.99; S.mesh(E.BALL, M, (.04, .10, .30), (.2, .4, 1.), .16, .2, .1)
def m_d1(u): S = space(-5.); swarm(S, float(D1(u)), float(D1(u-SH*2))); axes(S, .5); return S
c_d1 = orb((-.3, 200, 5, .7, (0, 0, 0), 0, 95), (.9, 130, 16, 6.8, (0, 0, 0), 14, 72), (6.4, 20, 24, 8., (0, 0, 0), 0, 62, .12))
def h_d1(F, u, VP): a = sm(u, 2.2, 2.8); panel(F, 120, [(math(r"|v\rangle\ \mapsto\ \hat{H}|v\rangle", 27, YE), a), (note("黄：向きがほとんど変わらない矢印"), a)])
D2 = osc((-.5, 1), (1., 1), (1.8, 0), (2.6, 1), (3.4, 0), (4.4, 1), (5.4, 0), (6.4, 1), (12, 1))
def m_d2(u):
    S = space(-5.); s = float(D2(u)); swarm(S, s, float(D2(u-SH*2)), sm(u, .2, 1.2)); k = sm(u, 1., 1.8)
    for n in range(3): v = P.VN[n]; L = 9*k; line(S, -v*L, v*L, EC[n], .35, .02, 40); vec(S, (0, 0, 0), v*U*(1-s+s*P.EN[n])*max(k, .01), EC[n], .085, .7, glow=.8)
    return S
c_d2 = orb((-.3, 20, 24, 8., (0, 0, 0), 0, 62, .12), (2.4, -20, 40, 5.4, (0, 0, .3), -10, 70, .10), (5, -95, 22, 7.2, (0, 0, .2), 4, 64, .25), (9, -140, 14, 7., (0, 0, .2), 0, 62, .28))
def h_d2(F, u, VP):
    s = float(D2(u)); a = sm(u, 2.6, 3.2)
    for n in range(3): lab(F, VP, P.VN[n]*U*(1-s+s*P.EN[n]), text("%.2f 倍" % (1-s+s*P.EN[n]), 32, EH[n], True), a, 0, -44)
    panel(F, 120, [(math(r"\hat{H}|n\rangle=E_n|n\rangle", 30, YE), a), (note(r"$|n\rangle\neq 0$ ：固有ベクトル　 $E_n$ ：固有値"), a), (note("一般には負や複素数の固有値もある"), sm(u, 5, 5.6))])
def eig(S, a=1., L=1.3, w=.022): axes(S, a, L, P.VN, EC, w, .5)
def m_d3(u):
    S = space(-4.2); k = sm(u, .2, 1.8); axes(S, 1-.6*k); from_ = I3; Vm = []
    for n in range(3): v = unit(AX[(1, 0, 2)[n]]*(1-k)*(1 if n != 0 else 1)+P.VN[n]*k); Vm.append(v); vec(S, (0, 0, 0), v*U, EC[n], .07, .6, glow=.6); line(S, -v*U*2*k, v*U*2*k, EC[n], .3, .016, 24)
    q = sm(u, 2.4, 3)
    for a, b in ((0, 1), (1, 2), (0, 2)): va, vb = Vm[a]*.45*q, Vm[b]*.45*q; poly(S, A([va, va+vb, vb]), WH, 1.2*q, .02)
    return S
c_d3 = orb((-.3, 20, 60, 4, (0, 0, 0), 30, 80), (1.8, 95, 22, 6.2, (0, 0, 0), 0, 62, .12), (7.8, 215, 26, 6.4, (0, 0, 0), 0, 62, .16))
def h_d3(F, u, VP):
    a = sm(u, 2., 2.6)
    for n in range(3): lab(F, VP, P.VN[n]*U, ket(f"E_{n+1}", EH[n], 22), a, 0, -40)
    panel(F, 120, [(math(s, 21, EH[n]), sm(u, 2.6+.5*n, 3.1+.5*n)) for n, s in enumerate((r"E_1=1-\frac{1}{\sqrt{2}}\approx 0.29", r"E_2=1", r"E_3=1+\frac{1}{\sqrt{2}}\approx 1.71"))]+[(math(r"\langle E_m|E_n\rangle=\delta_{mn}", 23), sm(u, 4.6, 5.2))])

# ---- 5 測定 ----
ZL = lambda n: (P.EN[n]-1)*3.4; YS = 13.
def shots(S, u, tm, lv, xs, nz, v=26., col=None, dots=.026):
    """準備した電子 → 測定器 (y=0) → 三つの目盛り (y=YS)。tm: 目盛りに届く時刻"""
    age = u-tm; y = YS+age*v; g = lambda y: np.stack([xs*np.clip(.3+y/25, .3, 1), y, ZL(lv)*np.clip(y/YS, 0, 1)+nz*np.clip(y/YS, 0, 1)], 1); f = (y < YS) & (y > -34); c = np.where((y < 0)[:, None], WH, A(EC)[lv]); S.seg(g(y-v*SH*1.5)[f], g(y)[f], c[f], 1.7*min(1, (45/max(f.sum(), 1))**.6), .05)
    k = age >= 0; e = np.exp(-np.clip(age[k], 0, 9)*7)[:, None]; cc = A(EC)[lv][k]*(1-.4*e)+.4*e; p = g(np.full(len(tm), YS-.03))[k]; S.seg(p, p, cc, .55+2.*e[:, 0], dots*(1+2*e[:, 0]))
def rig(S):
    for r, c in ((1.5, YL), (1.75, BL)): ring(S, A([0, 0, 0.]), A([0, 1., 0]), r, c, 1.3, .045, 6)
    M = np.diag([7., .15, 6.4, 1.]); M[:3, 3] = [0, YS+.08, -3.2]; S.mesh(CUBE[0], M, (.018, .022, .035), (.05, .1, .2), ref=.1); S.edges(CUBE[1], i=.7, M=M)
    for n in range(3): line(S, (-2.6, YS-.04, ZL(n)), (2.6, YS-.04, ZL(n)), EC[n], .45, .02)
r5 = np.random.default_rng(21); N5 = 26; T5 = np.linspace(.9, 7.6, N5)+r5.uniform(-.1, .1, N5); L5 = r5.choice(3, N5, p=P.PN); X5, Z5 = r5.uniform(-1.6, 1.6, N5), r5.normal(0, .05, N5)
def m_e1(u): S = space(-4.2); rig(S); shots(S, u, T5, L5, X5, Z5, 22., dots=.06); S.rush = 1.; return S
c_e1 = path((-.3, (-2.4, -14, 1.), (0, 4, 0), 14, 80), (2.0, (-.9, -3.4, .5), (0, 10, 0), -6, 80), (4.4, (-2.8, 3.2, 1.2), (.9, 13, 0), 0, 66), (8, (-3.8, 6.4, .4), (1.6, 13, 0), 3, 64))
def lev(F, VP, a, dx=-60):
    for n in range(3): lab(F, VP, (-2.7, YS-.1, ZL(n)), text(f"{P.EN[n]:.2f}", 36, EH[n], True), a, dx, 0)
def h_e1(F, u, VP): lev(F, VP, sm(u, 1.6, 2.2)); a = sm(u, 1, 1.6); panel(F, 120, [(math(r"\hat{H}^\dagger=\hat{H}\quad(H_{mn}=H_{nm}^{*})", 24), a), (math(r"\Rightarrow\ E_n\in\mathbb{R},\quad\langle E_m|E_n\rangle=\delta_{mn}", 24, YE), sm(u, 3, 3.6)), (note("測定器は模式図。目盛りの高さが、測定値"), sm(u, 4, 4.6)), (note("固有ベクトルは、正規直交に選べる"), sm(u, 4, 4.6))])
def m_e2(u):
    S = space(-4.2); eig(S, .9); vec(S, (0, 0, 0), P.B1*U, WH, .08, .7, glow=.8); o = np.zeros(3)
    for n in range(3):
        k = sm(u, 1.6+.6*n, 2.2+.6*n); c = P.VN[n]*P.CN[n]*U
        if k: vec(S, (0, 0, 0), c*k, EC[n], .075, .6, glow=.6); dash(S, c, P.B1*U*k+c*(1-k), EC[n], .8)
        q = sm(u, 4.4+.3*n, 4.9+.3*n)
        if q: dash(S, o, o+c*q, EC[n], 1.3, .03); 
        o = o+c
    return S
c_e2 = orb((-.3, 200, 6, 3.6, (0, 0, 0), -16, 80), (1.6, 150, 22, 6., (.5, 0, 0), 0, 62, .14), (5, 112, 30, 5.4, (.6, 0, 0), 4, 62, .18), (8.6, 84, 14, 5.6, (.6, 0, 0), 0, 62, .18))
def h_e2(F, u, VP):
    lab(F, VP, P.B1*U, ket("1", INK, 24), sm(u, .4, .9), 34, -30)
    for n in range(3): lab(F, VP, P.VN[n]*U*1.3, ket(f"E_{n+1}", EH[n], 20), sm(u, .8, 1.4), 0, -30)
    b = lambda n: sm(u, 2+.6*n, 2.6+.6*n); panel(F, 120, [(math(r"|1\rangle=\frac{1}{2}|E_1\rangle+\frac{1}{\sqrt{2}}|E_2\rangle+\frac{1}{2}|E_3\rangle", 22), b(0)), (math(r"P_n=|c_n|^2", 27, YE), sm(u, 4, 4.6))]+[(text(f"{P.EN[n]:.2f} が出る確率　{('1/4', '1/2', '1/4')[n]}", 31, EH[n]), sm(u, 4.6+.4*n, 5+.4*n)) for n in range(3)])
JP = ((1.1, 1), (4.6, 2)); RP = (3.7,)   # (時刻, 出た固有状態), 用意し直す時刻
def st_e3(u):
    v, o = P.B1, P.B1
    for s, n in JP:
        if u > s: k = 1-np.exp(-(u-s)*14); v = unit(P.B1*(1-k)+P.VN[n]*k)
    if RP[0] < u < JP[1][0]: k = sm(u, RP[0], RP[0]+.5); v = unit(P.VN[1]*(1-k)+P.B1*k)
    return v
E3 = ((1.1, 1), (2.0, 1), (2.8, 1), (4.6, 2), (5.6, 2), (6.4, 2), (7.2, 2))
def m_e3(u):
    S = space(-4.2); eig(S, .9); v = st_e3(u); on = [n for s, n in JP if u > s and not (n == 1 and u > RP[0])]; c = EC[on[-1]] if on else WH; vec(S, (0, 0, 0), v*U, c, .085, .8, glow=.9)
    for s, n in E3:
        w = u-s
        if 0 < w < 1.2: ring(S, P.VN[n]*U, P.VN[n], 3.2*w**.6, EC[n], 2*np.exp(-3*w), .04); ring(S, np.zeros(3), P.VN[n], 5*w**.6, EC[n], np.exp(-3*w), .02)
        if s in (1.1, 4.6) and w > 0: S.flash += .09*np.exp(-12*w)
    return S
c_e3 = shake(orb((-.3, -50, 14, 5.4, (.5, 0, 0), 8, 66, .1), (1.1, -34, 18, 5., (.6, 0, 0), 0, 64, .12), (3.6, 14, 30, 6.4, (.4, -.2, 0), 0, 62, .14), (4.6, 40, 26, 5.4, (.4, -.4, 0), -6, 64, .14), (8.8, 100, 24, 6.4, (.2, -.4, 0), 0, 62, .16)), 1.1, 4.6)
def h_e3(F, u, VP):
    d = [(s, n) for s, n in E3 if u > s and (s >= 4 or u < RP[0]+.2)]
    for n in range(3): lab(F, VP, P.VN[n]*U*1.3, ket(f"E_{n+1}", EH[n], 20), .9, 0, -30)
    q = note(r"用意した状態　 $|1\rangle$", 34, INK, True); rows = [(q, sm(u, .1, .5))]+[(text(f"{('一回目', '直後の二回目', '三回目', '四回目')[i]}　{P.EN[n]:.2f}", 36, EH[n], True), sm(u, s, s+.15)) for i, (s, n) in enumerate(d)]; panel(F, 120, rows, x=1400)
    F.put(note("理想的な測定で、固有値がすべて異なる場合"), W-60, 60, sm(u, 1.6, 2.2), "r")

# ---- 6 期待値と分散 ----
N6 = 2400; L6 = rng.choice(3, N6, p=P.PN); X6, Z6 = rng.uniform(-2.2, 2.2, N6), rng.normal(0, .07, N6); _u = np.linspace(0, 9, 9001); T6 = .5+np.interp(np.arange(1, N6+1), 1.9*_u+np.exp(1.0*_u)-1, _u); RM = np.cumsum(P.EN[L6])/np.arange(1, N6+1)
def m_f1(u): S = space(-4.2); rig(S); shots(S, u, T6, L6, X6, Z6, 26.); return S
c_f1 = path((-.3, (3.4, -9, 1.4), (0, 6, 0), -14, 78), (2.4, (2.6, 1.5, 1.6), (.8, 13, 0), 0, 68), (5.5, (-1.4, 4.4, .6), (1.7, 13, -.1), 4, 64), (9, (-3., 5.4, 1.6), (1.4, 13, .1), 0, 64))
def h_f1(F, u, VP):
    lev(F, VP, 1.); n = int((T6 <= u).sum()); a = sm(u, .8, 1.4); F.put(text(f"測定回数　{n}", 44, INK, True), 92, 175, a, "l"); F.put(note("確率に従う乱数によるシミュレーション"), 92, 232, a, "l"); F.card(1200, 120, 670, 400, a); g = Graph(F, 1290, 190, 540, 270, (0, 3.4), (0, 2), a); g.base(((0, "1"), (1, "10"), (2, "100"), (3, "1000")), ((0, "0"), (1, "1"), (2, "2"))); F.put(text("平均値（横軸：測定回数）", 26, MU), 1560, 152, a); g.line([0, 3.4], [1, 1], YE, .9, 2.5, (10, 8))
    if n: k = np.unique(np.geomspace(1, n, 200).astype(int)); g.line(np.log10(k), RM[k-1], INK, 1, 4.5); F.put(text(f"{RM[n-1]:.2f}", 40, INK, True), 1770, 215, a)
SX = lambda n: (P.EN[n]-1)*4.4; RAD = lambda p: .82*p**(1/3)
def beam(S, tilt=0., rot=0., xf=0.):
    R = np.array([[np.cos(rot), -np.sin(rot), 0], [np.sin(rot), np.cos(rot), 0], [0, 0, 1.]])@np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]]); o = A([xf, 0, 0]); f = lambda p: R@(A(p, float)-o)+o; a, b = f([-4.2, 0, 0]), f([4.2, 0, 0]); M = E.place(a, b-a); M[:3, :2] *= .07; M[:3, 2] *= np.linalg.norm(b-a); S.mesh(CYL, M, (.3, .33, .4), (.4, .5, .7), emi=.2); S.seg(a, b, (.4, .6, 1.), .4, -.05); P3 = [f([SX(n), 0, 0]) for n in range(3)]
    for n in range(3): ball(S, P3[n], RAD(P.PN[n]), EC[n], .35)
    return P3
FX = lambda u: float(pch((0, -2.4), (1., -2.4), (2.4, 1.4), (3.4, 0), (9, 0))(u))
def fulc(S, x): M = np.diag([.55, .55, 1.5, 1.]); M[:3, 3] = [x, 0, -1.55]; S.mesh(CONE, M, (.5, .5, .55), (.8, .8, 1.), emi=.3); ring(S, A([x, 0, -1.5]), A([0, 0, 1.]), .6, WH, 1., .02)
def m_f2(u): S = space(-1.6); x = FX(u); beam(S, .20*np.tanh(-x*1.6), 0., x); fulc(S, x); return S
c_f2 = orb((-.3, -140, 10, 7, (-1, 0, 0), 12, 72), (1.4, -112, 12, 7.6, (0, 0, 0), 0, 64, .08), (5.6, -76, 16, 9., (0, 0, .2), 0, 60, .17))
def h_f2(F, u, VP):
    x = FX(u)
    if x > -.01 and u > 3.2: [lab(F, VP, (SX(n), 0, RAD(P.PN[n])), text(f"{P.EN[n]:.2f}\n確率 {('1/4', '1/2', '1/4')[n]}", 30, EH[n], True), sm(u, 3.2, 3.6), 0, -52) for n in range(3)]
    a = sm(u, 1.2, 1.8); lab(F, VP, (0, 0, -1.5), text("つり合う点＝期待値", 34, INK, True), sm(u, 3.4, 3.9), 0, 62); panel(F, 120, [(math(r"\langle\hat{H}\rangle=\sum_n E_n P_n=1", 28, YE), a), (note("玉の重さ＝確率　→　期待値は重心"), sm(u, 2.4, 3))])
def m_f3(u):
    S = space(-1.6); w = 5.5*sm(u, 0, 2)*u; p = beam(S, 0., w); fulc(S, 0)
    for n in (0, 2):
        r = abs(SX(n)); ring(S, np.zeros(3), A([0, 0, 1.]), r, EC[n], .35, .02); a = w+(PI if n == 0 else 0); q = np.linspace(a-1.5, a, 40); poly(S, np.c_[np.cos(q)*r, np.sin(q)*r, 0*q], EC[n], 1.2*sm(u, .5, 1.5), .05)
    return S
c_f3 = orb((-.3, -76, 16, 9., (0, 0, .2), 0, 60, .17), (2.4, -40, 40, 8.4, (0, 0, -.9), 0, 62, .17), (6.4, 40, 26, 8.2, (0, 0, -.7), 5, 62, .18))
def h_f3(F, u, VP): panel(F, 120, [(math(r"\sigma^2=\sum_n (E_n-\langle\hat{H}\rangle)^2P_n", 25, YE), sm(u, .8, 1.4)), (math(r"=\frac{1}{2}\cdot\frac{1}{4}+0\cdot\frac{1}{2}+\frac{1}{2}\cdot\frac{1}{4}=\frac{1}{4}", 24), sm(u, 2.4, 3)), (note("分散は、重心まわりの慣性モーメント（全質量 1）"), sm(u, 3.2, 3.8))])
def v4(u): k = sm(u, 4.0, 6.6); th = np.arccos(P.VN[0]@P.B1); return (np.sin((1-k)*th)*P.B1+np.sin(k*th)*P.VN[0])/np.sin(th)
def m_f4(u):
    S = space(-3.6); eig(S, .45); v = v4(u); h = P.HM@v*sm(u, .6, 1.4)+v*(1-sm(u, .6, 1.4)); m = P.mean(v)*v; line(S, -v*U*1.7, v*U*1.7, WH, .28, .016, 24); vec(S, (0, 0, 0), v*U, WH, .06, .6); vec(S, (0, 0, 0), h*U, OR, .075, .7, glow=.8); k = sm(u, 1.8, 2.4)
    if k: vec(S, m*U, (m+(h-m)*k)*U, RD, .06, .9, glow=.9)
    return S
c_f4 = orb((-.3, -120, 70, 4.4, (.6, 0, 0), 20, 72), (1.8, -88, 48, 5., (1., -.3, 0), 0, 60, .14), (5, -50, 36, 5.2, (.9, .1, .2), 0, 60, .17), (8, 0, 24, 5.6, (.5, .7, .5), 0, 60, .17))
def h_f4(F, u, VP): v = v4(u); lab(F, VP, v*U, ket(r"\psi", INK, 23), 1, 30, -30); lab(F, VP, P.HM@v*U, math(r"\hat{H}|\psi\rangle", 21, HX["OR"]), sm(u, 1.4, 1.8), 36, 34); s = P.sd(v); m = (P.HM@v+P.mean(v)*v)/2; lab(F, VP, m*U, math(r"\sigma", 24, BAD), sm(u, 2.2, 2.6)*(s > .04), -34, 0); panel(F, 120, [(math(r"\hat{H}|\psi\rangle=\langle\hat{H}\rangle|\psi\rangle+\sigma|\psi_{\perp}\rangle", 24, YE), sm(u, 1.8, 2.4)), (text(f"期待値 {P.mean(v):.2f}　　標準偏差 {s:.2f}", 34), sm(u, 2.4, 3)), (note("固有ベクトルに重なると、標準偏差は 0"), sm(u, 5, 5.6))])

# ---- 7 内積 ----
def rotv(u, w=.9): a = w*u; return unit(P.PSI*np.cos(a)+np.cross(P.VN[2], P.PSI)*np.sin(a)+P.VN[2]*(P.VN[2]@P.PSI)*(1-np.cos(a))+.25*np.sin(1.7*a)*P.VN[2])
def m_g1(u):
    S = space(); axes(S, .6); v = rotv(u, .8); vec(S, (0, 0, 0), P.PHI*U, OR, .07, .6, glow=.7); vec(S, (0, 0, 0), v*U, BL, .07, .6, glow=.7); q = np.linspace(0, 1, 24)[:, None]; arc = P.PHI*(1-q)+v*q; arc /= np.linalg.norm(arc, axis=1)[:, None]; poly(S, arc*U*.4, YL, 1.4, .03); poly(S, A([rotv(z, .8) for z in np.linspace(u-1.6, u, 40)])*U, BL, .6, .025); return S
c_g1 = orb((-.3, 160, 10, 4, (0, 0, .5), 18, 78), (2.2, 118, 20, 5.4, (.2, .3, .5), 0, 62, .14), (9, 74, 14, 5.4, (.2, .3, .4), 0, 62, .17))
def h_g1(F, u, VP): v = rotv(u, .8); lab(F, VP, P.PHI*U, ket(r"\varphi", HX["OR"], 23), 1, 24, -34); lab(F, VP, v*U, ket(r"\psi", HX["BL"], 23), 1, 24, -34); a = sm(u, 3.6, 4.2); panel(F, 120, [(row(math(r"\langle\varphi|\psi\rangle\ =", 28, YE), text(f"{P.PHI@v:+.2f}", 50, INK, True)), a), (math(r"=\ \cos\theta", 24), sm(u, 5.4, 6)), (note("二つとも長さ 1 で、成分が実数の場合"), sm(u, 5.4, 6))])
def m_g2(u):
    S = space(); n = P.VN[0]; line(S, -n*U*1.6, n*U*1.6, GR, .5, .022, 24); v = rotv(u+.4, 1.0); c = v@n; vec(S, (0, 0, 0), v*U, WH, .07, .6, glow=.7); vec(S, (0, 0, 0), n*c*U, GR if c > 0 else RD, .10, .9, glow=1.4); q = np.linspace(.12, 1, 9)[:, None]; S.seg(q*v*U, q*n*c*U, YL, .5, -.014); d = unit(v-n*c); f = (np.linspace(0, 1, 9)+u*1.5) % 1; g = np.linspace(.12, 1, 9)
    b = (g*U)[:, None]*(v*f[:, None]+n*c*(1-f[:, None])); S.seg(b, b+.12*d, YL, 1.6, .03); S.seg((g*U)[:, None]*v+d*1.6, (g*U)[:, None]*v+d*.1, YL, .16, -.02); return S
c_g2 = orb((-.3, 30, 20, 4, (.4, .6, .4), -14, 74), (1.6, -20, 18, 5.6, (0, 0, 0), 0, 64, .28), (6.8, -75, 20, 6., (0, 0, 0), 0, 62, .28))
def h_g2(F, u, VP): v = rotv(u+.4, 1.0); c = v@P.VN[0]; lab(F, VP, P.VN[0]*U*1.6, ket("n", HX["GR"], 24), 1, 0, -34); lab(F, VP, v*U, ket(r"\psi", INK, 23), 1, 24, -34); a = sm(u, .8, 1.4); panel(F, 120, [(row(math(r"c_n=\langle n|\psi\rangle\ =", 27, YE), text(f"{c:+.2f}", 46, HX["GR"] if c > 0 else BAD, True)), a), (math(r"\langle n|\left(\sum_m c_m|m\rangle\right)=\sum_m c_m\delta_{nm}=c_n", 21), sm(u, 3, 3.6)), (note(r"直交する、長さ 1 の軸 $|n\rangle$ の場合"), sm(u, 3, 3.6))])
KZ, R7 = .55, 1.7
def m_g3(u):
    S = space(-3.); y0 = 9*u; q = np.linspace(y0-8, y0+44, 700); th = KZ*q; z = 0*q
    poly(S, np.c_[R7*np.cos(th), q, R7*np.sin(th)], BL, 1.1, .05); poly(S, np.c_[R7*np.cos(th), q, -R7*np.sin(th)], OR, 1.1, .05); poly(S, np.c_[z+R7, q, z][::20], YL, 1.6, .06); S.seg((0, y0-8, 0), (0, y0+44, 0), WH, .25, -.015); y = y0+5; t_ = KZ*y; o = A([0, y, 0]); ring(S, o, A([0, 1., 0]), R7, (.5, .6, .8), .8, .02)
    vec(S, o, o+[R7*np.cos(t_), 0, R7*np.sin(t_)], BL, .055, .7); vec(S, o, o+[R7*np.cos(t_), 0, -R7*np.sin(t_)], OR, .055, .7); vec(S, o, o+[R7, 0, 0], YL, .07, .9, glow=.9)
    for k in range(int((y0-8)//6), int((y0+44)//6)+1): ring(S, A([0, 6.*k, 0]), A([0, 1., 0]), 2.7, (.15, .35, .8), .5, .02, 40)
    S.rush = 1.3; return S
def c_g3(u): y = 9*u; k = sm(u, 5.4, 7.6); return A([-.5+.5*np.sin(.8*u), y, .35+.3*np.sin(.6*u)])*(1-k)+A([6.2, y+.8, 2.6])*k, A([1.35, y+8, -.05])*(1-k)+A([0, y+6.6, .1])*k, A([.22*np.sin(.7*u)*(1-k), 0, 1.]), 74
def h_g3(F, u, VP):
    o = A([0, 9*u+5, 0]); t_ = KZ*(9*u+5); lab(F, VP, o+[R7*np.cos(t_), 0, R7*np.sin(t_)], math("c", 24, HX["BL"]), 1, 0, -30); lab(F, VP, o+[R7*np.cos(t_), 0, -R7*np.sin(t_)], math("c^{*}", 24, HX["OR"]), 1, 0, 34); lab(F, VP, o+[R7, 0, 0], math("c^{*}c=|c|^2", 22, YE), 1, 60, 56); a = sm(u, 2.6, 3.2); b = sm(u, 6., 6.6)
    panel(F, 120, [(math(r"\langle\varphi|\psi\rangle=\sum_n\varphi_n^{*}\psi_n", 27, YE), a), (math(r"\langle\psi|\psi\rangle=\sum_n|\psi_n|^2\ \geq\ 0", 24), sm(u, 4.6, 5.2))]); panel(F, 430, [(note("例：成分が (1, i) の矢印"), b), (math(r"1^2+i^2=0", 24, BAD), b), (math(r"1^{*}1+i^{*}i=2", 24, OK), sm(u, 7.2, 7.8))])
def m_g4(u):
    S = space(-4.2); eig(S, 1.); v = rotv(u*1.2+1, .9); M = np.eye(4)*U; M[3, 3] = 1; S.mesh(E.BALL, M, (.03, .08, .22), (.25, .5, 1.), .14, .2, .1); vec(S, (0, 0, 0), v*U, WH, .075, .7, glow=.8); poly(S, A([rotv(z*1.2+1, .9) for z in np.linspace(u-2.4, u, 60)])*U, WH, .8, .03); c = P.VN@v
    for n in range(3): q = P.VN[n]*c[n]*U; vec(S, (0, 0, 0), q, EC[n], .06, .6); dash(S, v*U, q, EC[n], .7)
    return S
c_g4 = orb((-.3, 120, 60, 9, (0, 0, 0), 0, 66), (1.8, 60, 20, 6.8, (0, 0, 0), -5, 62, .14), (8.4, -70, 22, 7., (0, 0, 0), 0, 62, .17))
def h_g4(F, u, VP):
    a = lambda s: sm(u, s, s+.6); panel(F, 120, [(math(r"\||\psi\rangle\|=\sqrt{\langle\psi|\psi\rangle}", 24), a(2.6)), (math(r"\langle\varphi|\psi\rangle=0\ \Leftrightarrow\ \varphi\perp\psi", 24), a(3.6)), (math(r"P_n=|\langle n|\psi\rangle|^2", 26, YE), a(4.6))]); p = (P.VN@rotv(u*1.2+1, .9))**2; x, y, w = 1370, 440, 460; F.card(x-40, y, w+80, 130, a(4.8)); s = 0; F.put(note("三つの確率（合計は、常に 1）"), x+w/2, y+34, a(4.8))
    for n in range(3): F.rect(x+w*s, y+66, max(w*p[n]-3, 0), 38, EH[n], .9*a(4.8)); s += p[n]

# ---- 8 双対ベクトル ----
def planes(S, f, k0, k1, step, size, col=OR, i=.6, al=.06):
    n2 = f@f
    for k in range(k0, k1+1): plane(S, f/n2*k*step*U, f, size, col, i*(1.5 if k == 0 else 1), al)
def m_h1(u):
    S = space(-4.2); axes(S, .4); k = sm(u, 2.4, 4.); vec(S, (0, 0, 0), P.PHI*U, OR, .07, .6, alpha=1., glow=.7*(1-.6*k)); r = [rotv(u*1.1+j*1.9, .8)*(.75+.35*np.sin(u+j)) for j in range(3)]
    if k: n = P.PHI; [plane(S, n*(j/3)*U*k, n, 2.7, OR, .7*k, .07*k) for j in range(-3, 5)]
    for j, v in enumerate(r): vec(S, (0, 0, 0), v*U*sm(u, 4+.4*j, 4.6+.4*j), (BL, GR, PK)[j], .06, .6)
    return S
R1 = lambda u, j: rotv(u*1.1+j*1.9, .8)*(.75+.35*np.sin(u+j))
c_h1 = orb((-.3, 100, 12, 4., (.4, .3, .6), 14, 76), (2.4, 40, 14, 6., (.4, .3, .5), 0, 64, .12), (5, -20, 16, 8.4, (0, 0, .2), 0, 62, .16), (9.4, -70, 20, 8.6, (0, 0, .2), 0, 62, .17))
def h_h1(F, u, VP):
    lab(F, VP, P.PHI*U, ket(r"\varphi", HX["OR"], 22), 1-sm(u, 2.4, 3), 24, -34); a = sm(u, .8, 1.4)
    for j in range(3): v = R1(u, j); lab(F, VP, v*U, text(f"{P.PHI@v:+.2f}", 32, (HX["BL"], HX["GR"], HX["PK"])[j], True), sm(u, 4.6+.4*j, 5+.4*j), 20, -30)
    panel(F, 120, [(math(r"\langle\varphi|:\ |v\rangle\ \mapsto\ \langle\varphi|v\rangle\in\mathbb{C}", 26, YE), a), (math(r"\langle\varphi|(\alpha|v\rangle+\beta|w\rangle)=\alpha\langle\varphi|v\rangle+\beta\langle\varphi|w\rangle", 19), sm(u, 5.4, 6))])
K8 = 40.; Q8 = lambda u: float(pch((-1, -.12), (0, -.06), (1.2, .04), (3., .32), (6.6, .93), (7.4, 1), (12, 1))(u))
def m_h2(u):
    S = space(-9.); d = P.PSI; q = max(Q8(u), 0); q0 = max(Q8(u-SH), 0); S.seg((0, 0, 0), d*K8, WH, .35, -.05); S.seg((0, 0, 0), d*K8*q, BL, 1., -.09); S.seg(d*K8*q0, d*K8*q, WH, 2.5, .22); f = P.PHI
    for k in range(0, 11):
        c = d*K8*k/8; plane(S, c, f, 7., OR, .9, .032, 6)
        if q*8 >= k-1e-6: s = np.interp(k/8, [Q8(z) for z in np.linspace(-1, 7.4, 400)], np.linspace(-1, 7.4, 400)); w = max(u-s, 0); [ring(S, c, f, r*w**.6, YL, 2*np.exp(-2.2*w), .06) for r in (3., 5.)] if w < 2 else None
    if u > 7.2: vec(S, d*K8*.94, d*K8, WH, .16, .9, glow=1.)
    S.rush = 1.6*(u < 6.6); S.grid = (-9., (.10, .32, .75), .6); return S
def c_h2(u): d = P.PSI; q = Q8(u-.18); s = unit(np.cross(d, [0, 0, 1.])); n = np.cross(s, d); k = sm(u, 5.8, 8); return d*K8*q-d*(5.5+4*k)-s*(1.3+7*k)+n*(1.1+1.5*k), d*K8*(q+.10*(1-k))+s*(1.6+1.0*k), n+.25*s*np.sin(.9*u), 76
def h_h2(F, u, VP):
    q = max(Q8(u), 0); k = int(q*8+1e-6)
    for j in range(1, 9): lab(F, VP, P.PSI*K8*j/8, text(f"{j}/9", 34, HX["OR"], True), float(q*8 >= j-1.6)*(1 if np.linalg.norm(P.PSI*K8*j/8-c_h2(u)[0]) > 4 else 0), 0, -48)
    a = sm(u, .6, 1.2); panel(F, 120, [(row(math(r"\langle\varphi|v\rangle\ =", 28, YE), text(f"{q*8/9:.3f}", 52, INK, True)), a), (text(f"貫いた面　{k} 枚", 36, HX["OR"], True), a), (note(r"面は $\langle\varphi|v\rangle$ が 1/9 増えるごとに一枚"), sm(u, 2, 2.6))]); panel(F, 430, [(math(r"\frac{2}{3}\cdot\frac{2}{3}+\frac{1}{3}\cdot\frac{2}{3}+\frac{2}{3}\cdot\frac{1}{3}=\frac{8}{9}", 24, OK), sm(u, 7.4, 7.9))])
def f3(u): L = float(pch((0, 1), (2, 1), (3.6, 1.7), (5.2, .7), (6.6, 1.2), (10, 1.2))(u)); return rotv(u*.7, .8)*L*.8
def m_h3(u): S = space(-5.); f = f3(u); axes(S, .4); planes(S, f, -3, 5, .25, 2.9, OR, .7, .045); vec(S, (0, 0, 0), f*U, WH, .08, .8, glow=.9); return S
c_h3 = orb((-.3, 0, 40, 12, (0, 0, 0), -12, 66), (2, 60, 14, 8.2, (.2, .2, .2), 0, 62, .24), (8.8, 160, 22, 9., (0, 0, .2), 0, 62, .26))
def h_h3(F, u, VP):
    lab(F, VP, f3(u)*U, ket(r"\varphi", INK, 24), 1, 24, -34); a = sm(u, 1.8, 2.4); b = sm(u, .4, 1.); panel(F, 120, [(row(math(r"|\varphi\rangle=", 21), mat(((r"\varphi_1",), (r"\varphi_2",), (r"\varphi_3",)), (INK,), 30, 62), math(r"\leftrightarrow\ \langle\varphi|=", 21, HX["OR"]), mat(((r"\varphi_1^{*}", r"\varphi_2^{*}", r"\varphi_3^{*}"),), (HX["OR"],)*3, 30, 62)), b), (math(r"\alpha\langle\varphi|+\beta\langle\chi|\ \in\ V^{*}", 25, YE), sm(u, 4.6, 5.2)), (math(r"\alpha|\varphi\rangle\ \leftrightarrow\ \alpha^{*}\langle\varphi|", 23), sm(u, 5.6, 6.2)), (note("矢印が長いほど、面の間隔は狭い"), a)])
def m_h4(u):
    S = space(-3.6); axes(S, .4); [plane(S, A([k/4*U*sm(u, 0, .8), 0, 0]), P.B1, 2.1, OR, .7, .06) for k in range(-1, 6)]; k = sm(u, 1.6, 2.3); vec(S, (0, 0, 0), P.B1*U, WH, .06, .6); vec(S, (0, 0, 0), (P.B1*(1-k)+P.HM@P.B1*k)*U, YL, .08, .8, glow=.9*k); return S
c_h4 = orb((-.3, -130, 20, 5, (.5, 0, 0), 12, 74), (1.8, -70, 26, 6.4, (1., 0, 0), 0, 62, .15), (6.2, -30, 34, 6.6, (1., 0, 0), 0, 60, .17))
def h_h4(F, u, VP): lab(F, VP, P.B1*U, ket(r"\psi", INK, 22), 1, 20, -36); lab(F, VP, P.HM@P.B1*U, math(r"\hat{H}|\psi\rangle", 22, YE), sm(u, 2.2, 2.6), 40, 30); panel(F, 120, [(math(r"\langle\varphi|\psi\rangle", 28), sm(u, .4, .9)), (math(r"\langle\psi|\hat{H}|\psi\rangle=\sum_n E_n|\langle E_n|\psi\rangle|^2", 24, YE), sm(u, 2.2, 2.8)), (math(r"=\ 1\ =\ \langle\hat{H}\rangle", 25), sm(u, 3.2, 3.8)), (note("ψ が箱1の状態なら、面 4 枚ぶん＝ 4/4"), sm(u, 3.2, 3.8))])

# ---- まとめ ----
I0 = (-.3, 1.75, 3.75, 5.5, 8.7); BIG = ("状態は　ベクトル", "物理量は　演算子", "測定値は　固有値")
def big(i):
    def h(F, u, VP): a = sm(u, I0[i]+.05, I0[i]+.3); F.put(text(BIG[i], 92, INK, True), W/2, 210, a)
    return h
def h_i4(F, u, VP): a = sm(u, I0[3]+.05, I0[3]+.35); F.put(math(r"P_n=|\langle n|\psi\rangle|^2", 56, YE), W/2, 125, a)
def h_end(F, u, VP):
    e = END-T["i1"]; F.put(text("これが、量子力学の言葉", 78, INK, True), W/2, 330, sm(u, 9.1, 9.6)*(1-sm(u, e-4.9, e-4.5))); k = sm(u, e-4.6, e-4.); F.rect(0, 0, W, H, "#05070F", .8*k); F.put(text("量子力学の言葉", 68, INK, True), W/2, 330, k)
    F.put(text("音声　VOICEVOX:玄野武宏\n三つの箱の模型（エネルギーの単位 E0）。測定結果は実測値ではなく、確率に従う乱数。\n立体図の矢印は、係数が実数の場合だけを描いている。一般の係数は複素数。\n矢印を徐々に変形させる動きは見やすさのためのもので、時間発展ではない。", 28, MU), W/2, 600, k)


L = lambda k, m, c, h, d=.3: (T[k]-d, T[k], k[0], m, c, h)
SHOTS = [(0, 0, "", m_forest, c_forest, h_title), L("a1", m_a1, c_a1, h_a1, .2)]+[L(k, *map(globals().get, (f"m_{k}", f"c_{k}", f"h_{k}"))) for k, *_ in LINES[1:-1]]+[(T["i1"]+I0[i], T["i1"], "", m, c, h) for i, (m, c, h) in enumerate((
    (m_b2, lambda u: c_b2(u*1.5+1), big(0)), (lambda u: m_d1(u-1.2), lambda u: c_d1(u-1.2), big(1)), (lambda u: m_f1(u+1.5), lambda u: c_f1(u-3.4), big(2)), (m_g4, lambda u: c_g4(u-3.8), h_i4), (m_forest, c_forest, h_end)))]


@lru_cache(4)
def sub(s): a = text(s, 38).getchannel("A"); b = Image.new("L", (a.width+60, a.height+60)); b.paste(a, (30, 30)); return tint(b.filter(ImageFilter.GaussianBlur(7)).point(lambda v: min(255, v*3)), "#04060C"), text(s, 38)
def shot(t): return max(k for k, s in enumerate(SHOTS) if s[0] <= t)
def frame(t):
    i = shot(t); s, o, ch, mk, c, h = SHOTS[i]; sh = min(SH, max(t-s, 1e-3)); cut = i > 0 and not (s == T["d2"]-.3 or s == T["f3"]-.3)   # d1→d2, f2→f3 は続きの動き
    def make(x): S = mk(x-o); dust(S, c(x-o)[0]); S.flash += .10*np.exp(-(x-s)*18)*cut; return S
    im, VP = E.render(make, lambda x: c(x-o), t, sh); F = Frame(im); h(F, t-o, VP)
    if ch:
        b = [k for k in T if k[0] == ch]; a = sm(t, T[b[0]]-.1, T[b[0]]+.3); e = text(CH[ch], 32, INK, True); F.rect(50, 40, e.width+56, 62, "#05070F", .72*a, 12); F.rect(50, 40, 8, 62, HX["BL"], a, 4); F.put(e, 82, 72, a, "l")
    im = F.done()
    for k, st in T.items():
        if st-.05 <= t < st+DUR[k]+GAP-.1:
            for el in sub(SUBS[k]): im.paste(el, (int(W/2-el.width/2), int(985-el.height/2)), el)
    v = sm(t, 0, .4)*(1-sm(t, END-.7, END-.05)); return Image.eval(im, lambda p: int(p*v)) if v < 1 else im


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
                              "-preset", "fast", "-crf", "20", "-threads", "1", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k/FPS).tobytes())
        p.stdin.close(); raise SystemExit(p.wait())
