"""時刻 t のコマを描く。使い方:
  python render.py still out.png a1+3 b2+4 ...   指定時刻の一覧画像
  python render.py chunk i N out.mp4             全体を N 分割した i 番目を書き出す
左に3D、右に数式とグラフ。3Dの光る面とグラフの縦線は、同じ変数 (act, val) から描く。
"""
import io, json, subprocess, sys
from functools import lru_cache
from pathlib import Path
import cairo, moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import physics as ph
from shader import FS, VS
from script import SCRIPT

HERE = Path(__file__).parent; FPS, W, H, PI = 24, 1920, 1080, np.pi
DUR = json.loads((HERE/"build/durations.json").read_text()); LINES = SCRIPT["all"]; SUBS = {k: s for k, s, _ in LINES}
GAP, T, t = 0.55, {}, 3.0
for k, *_ in LINES:
    if k in ("b1", "c1", "d1", "e1", "f1", "g1"): t += 0.6
    T[k] = t; t += DUR[k]+GAP
END = t+4.4
INK, MU, CR, CT, CF, BAD, OK, YE = "#EFEFEF", "#A8A8B4", "#338CED", "#E76624", "#00A888", "#FF8A80", "#8FE3B0", "#FFD166"
BG = (11, 11, 16)
N, L_, M_ = 4, 2, 1; B4 = ph.box(N, L_); RIN, ROUT = ph.turn(N, L_); RNODE = 12.; WALL = lambda l, m=M_: np.arcsin(m/np.sqrt(l*(l+1)))

ctx = moderngl.create_standalone_context(backend="egl", libgl="libGL.so.1", libegl="libEGL.so.1")
prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()), "2f", "p")])
fbo = lru_cache(4)(lambda s: ctx.simple_framebuffer((s, s), 3))


def smooth(t, a, b): x = np.clip((t-a)/(b-a), 0, 1); return float(x*x*(3-2*x))
def path(t, *kv):
    """(時刻, 値) の列を滑らかに結ぶ。"""
    v = kv[0][1]
    for (a, x), (b, y) in zip(kv, kv[1:]):
        if t > a: v = x+(y-x)*smooth(t, a, b)
    return v
def rgb(c): return tuple(int(c[i:i+2], 16)/255 for i in (1, 3, 5))
def hue(p): return .5+.5*np.cos(np.asarray(p)[..., None]+np.array([0, -2, 2])*PI/3)


# ---------- 3D ----------
def basis(az, el):
    a, e = np.radians(az), np.radians(el); ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    return np.array([-sa, ca, 0]), np.array([-ca*se, -sa*se, ce]), np.array([-ca*ce, -sa*ce, -se])


@lru_cache(None)
def norms(n, l, m):
    r, t = np.linspace(0, ph.box(n, l), 6001), np.linspace(0, PI, 3001); return float(abs(ph.R(r, n, l)).max())*(2/n)**l, float(abs(ph.Th(t, l, m)).max())


def solid(size, az, el, n=N, l=L_, m=M_, w=(1, 1, 1), cut=1., act=0, val=0., mm=None):
    """act: 1=球面 r=val (a0), 2=円錐 θ=val, 3=半平面 φ=val"""
    X, Y, Z = basis(az, el); f = fbo(size); f.use(); Rm, Tm = norms(n, l, m); B = ph.box(n, l); pad = lambda c: tuple(c+[0.]*(5-len(c)))
    u = dict(S=(size, size), X=tuple(X), Y=tuple(Y), Z=tuple(Z), L=tuple(-.45*X+.7*Y-.55*Z), a=pad(ph.coR(n, l)), b=pad(ph.coT(l, m)), n=n, B=B, Rm=Rm, Tm=Tm,
             mm=m if mm is None else mm, l=l, am=abs(m), pk=act, pv=val/B if act == 1 else val, wR=w[0], wT=w[1], wF=w[2], cut=cut)
    for k, v in u.items(): prog[k].value = v
    vao.render(moderngl.TRIANGLE_STRIP); return np.frombuffer(f.read(components=3), "u1").reshape(size, size, 3)[::-1]


def proj(p, az, el, cx, cy, size):
    X, Y, Z = basis(az, el); p = np.atleast_2d(p); d = p@Z+4; return cx+p@X/d*3.5*size/2, cy-p@Y/d*3.5*size/2


# ---------- 文字 ----------
@lru_cache(None)
def font(size, bold=False): return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular"), size, index=0)
def tint(a, color): im = Image.new("RGBA", a.size, color); im.putalpha(a); return im


@lru_cache(256)
def text(s, size, color=INK, bold=False):
    f = font(size, bold); ls = s.split("\n"); bs = [f.getbbox(x) for x in ls]; lh = int(size*1.42); w = max(b[2] for b in bs)+4
    im = Image.new("L", (w, lh*len(ls)+12), 0); d = ImageDraw.Draw(im)
    for i, x in enumerate(ls): d.text(((w-bs[i][2])/2, i*lh), x, font=f, fill=255)
    return tint(im, color)


@lru_cache(128)
def math(s, size, color=INK):
    from matplotlib import mathtext, rcParams
    from matplotlib.font_manager import FontProperties
    rcParams["mathtext.fontset"] = "cm"; b = io.BytesIO()
    mathtext.math_to_image(f"${s}$", b, prop=FontProperties(size=size), dpi=144, format="png", color="black")
    return tint(Image.open(b).convert("L").point(lambda v: 255-v), color)


class Frame:
    """cairo で図形を描き、最後に文字を重ねる。"""
    def __init__(s):
        s.a = np.zeros((H, W, 4), "u1"); s.a[..., :3] = BG[::-1]; s.sf = cairo.ImageSurface.create_for_data(s.a, cairo.FORMAT_RGB24, W, H); s.c = cairo.Context(s.sf); s.q = []
        s.c.set_line_join(cairo.LINE_JOIN_ROUND); s.c.set_line_cap(cairo.LINE_CAP_ROUND)

    def paste(s, im, x, y, a=1.):
        h, w = im.shape[:2]; x, y = int(x), int(y); y0, y1 = max(0, y), min(H, y+h); x0, x1 = max(0, x), min(W, x+w); s.sf.flush(); D = s.a[y0:y1, x0:x1, :3]; S = im[y0-y:y1-y, x0-x:x1-x, ::-1]
        D[:] = S if a >= 1 else (D*(1-a)+S*a).astype("u1"); s.sf.mark_dirty()

    def put(s, el, x, y, a=1., anchor="c"):
        if a > .004: s.q.append((el, x-(el.width/2 if anchor == "c" else el.width if anchor == "r" else 0), y-el.height/2, a))

    def pen(s, col, a=1., w=3., dash=()): s.c.set_source_rgba(*rgb(col), a); s.c.set_line_width(w); s.c.set_dash(dash)
    def seg(s, x0, y0, x1, y1, col, a=1., w=2., dash=()):
        s.pen(col, a, w, dash); s.c.move_to(x0, y0); s.c.line_to(x1, y1); s.c.stroke()
    def poly(s, x, y, col, a=1., w=4., dash=()):
        s.pen(col, a, w, dash); s.c.new_path()
        for p in zip(x, np.clip(y, -4000, 4000)): s.c.line_to(*p)
        s.c.stroke()
    def rect(s, x, y, w, h, col, a=1., r=0):
        s.c.set_source_rgba(*rgb(col), a); s.c.new_path()
        if r:
            for i, (cx, cy) in enumerate(((x+w-r, y+r), (x+w-r, y+h-r), (x+r, y+h-r), (x+r, y+r))): s.c.arc(cx, cy, r, (i-1)*PI/2, i*PI/2)
            s.c.close_path()
        else: s.c.rectangle(x, y, w, h)
        s.c.fill()
    def dot(s, x, y, a=1., col=INK, r=9):
        s.c.new_path(); s.c.arc(x, y, r, 0, 2*PI); s.c.set_source_rgba(*(v/255 for v in BG), a); s.c.fill_preserve(); s.pen(col, a, 4); s.c.stroke()
    def arrow(s, x0, y0, x1, y1, col, a=1.):
        s.seg(x0, y0, x1, y1-np.sign(y1-y0)*10, col, a, 5); k = np.sign(y1-y0); s.c.set_source_rgba(*rgb(col), a); s.c.move_to(x1, y1); s.c.line_to(x1-11, y1-20*k); s.c.line_to(x1+11, y1-20*k); s.c.close_path(); s.c.fill()

    def done(s):
        s.sf.flush(); im = Image.fromarray(s.a[..., 2::-1].copy())
        for el, x, y, a in s.q:
            if a < 1: el = el.copy(); el.putalpha(el.getchannel("A").point(lambda v: int(v*a)))
            im.paste(el, (int(x), int(y)), el)
        return im


class Graph:
    def __init__(g, F, x, y, w, h, xr, yr, a=1.): g.F, g.x, g.y, g.w, g.h, g.xr, g.yr, g.a = F, x, y, w, h, xr, yr, a
    def X(g, v): return g.x+(np.asarray(v)-g.xr[0])/(g.xr[1]-g.xr[0])*g.w
    def Y(g, v): return g.y+g.h-(np.asarray(v)-g.yr[0])/(g.yr[1]-g.yr[0])*g.h
    def wall(g, p, q, a=1., label=None):
        g.F.rect(g.X(p), g.y, g.X(q)-g.X(p), g.h, "#FFFFFF", .13*a*g.a)
        if label: g.F.put(text(label, 24, MU), g.X((p+q)/2), g.y+22, a*g.a)
    def base(g, xt=(), yt=((0, "0"),)):
        for v, s in yt: g.F.seg(g.x, g.Y(v), g.x+g.w, g.Y(v), "#4A4A56", g.a, 2); g.F.put(text(s, 24, MU), g.x-14, g.Y(v), g.a, "r")
        for v, s in xt: g.F.seg(g.X(v), g.y+g.h, g.X(v), g.y+g.h+8, MU, g.a, 2); g.F.put(text(s, 24, MU), g.X(v), g.y+g.h+28, g.a)
    def line(g, x, y, col, a=1., w=4.5, dash=()):
        g.F.c.save(); g.F.c.rectangle(g.x, g.y, g.w, g.h); g.F.c.clip(); g.F.poly(g.X(x), g.Y(y), col, a*g.a, w, dash); g.F.c.restore()
    def probe(g, v, a=1.): g.F.seg(g.X(v), g.y, g.X(v), g.y+g.h, "#FFFFFF", .95*a*g.a, 3)
    def node(g, v, a=1., label="節"): g.F.dot(g.X(v), g.Y(0), a*g.a); g.F.put(text(label, 26, INK, True), g.X(v)+26, g.Y(0)-24, a*g.a, "l")


def strip(F, x, y, w, cols, a=1.): F.paste(np.repeat((np.clip(cols, 0, 1)*255).astype("u1")[None], 30, 0), x, y, a)
def tone(v, p): k = np.minimum(1, abs(v))[:, None]**p; return np.array(BG)/255*(1-k)+hue(np.where(v < 0, PI, 0.))*k
def head(F, s, col, a=1.):
    el = text(s, 44, INK, True); F.put(el, GX-60, 92, a, "l"); F.rect(GX-60, 128, el.width, 6, col, a, 3)
def verdict(F, ok, s, y, a=1.): F.put(text(("○ " if ok else "× ")+s, 32, OK if ok else BAD, True), GX+GW, y, a, "r")


GX, GW = 1010, 800; SZ = 900; CXY = (450, 490)
def cam(t): return -45+13*np.sin(t*.32), 27+3*np.sin(t*.21)
def left(F, t, cap=None, **k):
    az, el = cam(t); F.paste(solid(SZ, az, el, **k), CXY[0]-SZ/2, CXY[1]-SZ/2)
    if cap: F.put(text(cap, 26, MU), CXY[0], 916)
    x, y = proj([0, 0, 1.13], az, el, *CXY, SZ); F.put(math("z", 15), x[0]+22, y[0]+6); return az, el


# ---------- 右側のグラフ ----------
PHT = ((0, "0"), (PI/2, "π/2"), (PI, "π"), (1.5*PI, "3π/2"), (2*PI, "2π")); THT = ((0, "北極 0°"), (PI/2, "赤道 90°"), (PI, "南極 180°"))
RT = tuple((v, str(v)) for v in (0, 10, 20, 30, 40))
def g_phi(F, y, h, m=1., a=1., ticks=True, st=True, x=None, w=None, wall=0):
    g = Graph(F, x or GX, y, w or GW, h, (0, 2*PI), (-1.3, 1.3), a); p = np.linspace(0, 2*PI, 500); g.base(PHT if ticks else (), ((1, "1"), (0, "0"), (-1, "−1")) if ticks else ((0, ""),))
    g.line(p, np.sin(m*p), CF, .75, 3, (10, 9)); g.line(p, np.cos(m*p), CF)
    if st: strip(F, g.x, y+h+(52 if ticks else 8), g.w, hue(m*np.linspace(0, 2*PI, g.w)), a)
    return g
def g_theta(F, y, h, l=2., m=1, a=1., ticks=True, st=True, wall=1., x=None, w=None):
    g = Graph(F, x or GX, y, w or GW, h, (0, PI), (-1.3, 1.3), a); p = np.linspace(1e-3, PI-(1e-3 if l == round(l) else .025), 700); f = ph.Th(p, l, m); f = f/abs(f[p < PI*.62]).max(); q = WALL(l)
    if wall: g.wall(0, q, wall, "壁" if ticks else None); g.wall(PI-q, PI, wall, "壁" if ticks else None)
    g.base(THT if ticks else ()); g.line(p, f, CT)
    if st: strip(F, g.x, y+h+(52 if ticks else 8), g.w, tone(np.interp(np.linspace(0, PI, g.w), p, f), 1.6), a)
    return g
def g_u(F, y, h, n=4., l=2, a=1., ticks=True, st=True, wall=1., x=None, w=None):
    g = Graph(F, x or GX, y, w or GW, h, (0, B4), (-1.3, 1.3), a); r = np.linspace(1e-4, B4, 700); i, o = ph.turn(n, l); f = r*ph.R(r, n, l); s = abs(f[r < o]).max(); R0 = abs(ph.R(r, n, l)[r < o]).max()
    if wall: g.wall(0, i, wall, "壁" if ticks else None); g.wall(o, B4, wall, "エネルギー不足" if ticks else None)
    g.base(RT if ticks else ()); g.line(r, f/s, CR)
    if ticks: F.put(math(r'r/a_0', 14, MU), g.x+g.w-16, y+h+28, a)
    if st: strip(F, g.x, y+h+(52 if ticks else 8), g.w, tone(ph.R(np.linspace(1e-4, B4, g.w), n, l)/R0, 1.), a)
    return g


# ---------- 場面 ----------
def sc_open(t):
    F = Frame(); s = smooth(t, T["a2"]-.9, T["a2"]+.6); az, el = cam(t); cut = smooth(t, T["a1"]+3, T["a1"]+5.6)
    F.paste(solid(SZ, az, el, cut=cut), 510*(1-s), CXY[1]-SZ/2)
    a = smooth(t, .3, .9)*(1-smooth(t, 2.6, 3.1)); F.rect(0, 0, W, H, "#0B0B10", .6*a); F.put(text("波動関数は、なぜあの形になるのか", 76, INK, True), W/2, 470, a); F.put(text("数式・グラフ・3DCG の対応で見る", 36, MU), W/2, 580, a)
    F.put(text("明るさ：確率密度（薄い部分を強調）　色：波の位相", 26, MU), W/2, 916, smooth(t, T["a1"], T["a1"]+.6)*(1-s))
    A = T["a2"]; F.put(math(r"\psi\;=", 30), 1010, 130, smooth(t, A+.2, A+.8))
    for i, (tex, col, lab, x, at) in enumerate(((r"R(r)", CR, "中心からの距離", 1190, 2.3), (r"\Theta(\theta)", CT, "北極から南極へ", 1450, 4.2), (r"e^{\,i\,m\,\varphi}", CF, "軸のまわり", 1690, 6.4))):
        a = smooth(t, A+at, A+at+.6); F.put(math(tex, 30), x, 126, a); F.rect(x-95, 172, 190, 6, col, a, 3); F.put(text(lab, 26, MU), x, 204, a)
        if i < 2: F.put(math(r"\times", 24, MU), x+(130 if i == 0 else 122), 130, a)
        y = 270+i*205
        if a > 0: (g_u, g_theta, g_phi)[i](F, y, 130, a=a, ticks=False, wall=0); F.put(math((r"r", r"\theta", r"\varphi")[i], 22, MU), GX+GW+26, y+66, a)
    return F.done()


def sc_rule(t):
    F = Frame(); A, B = T["b1"], T["b2"]; g = Graph(F, 160, 290, 1600, 560, (-5.6, 4.4), (-1.75, 1.75)); K, Q = 2.2, .8; d = np.arctan(Q/K)
    def f(x, e): return np.where(x < 0, np.cos(K*x+d+e), np.cos(d+e)*np.cosh(Q*np.maximum(x, 0))-K/Q*np.sin(d+e)*np.sinh(Q*np.maximum(x, 0)))
    F.put(text("共通の規則：エネルギーの余りが、波の曲がり方を決める", 42, INK, True), W/2, 80); F.put(math(r"\dfrac{f''}{f}\;=\;\dfrac{2M}{\hbar^2}\,(V-E)", 24), W/2, 190)
    b = smooth(t, B, B+.6); g.wall(0, 4.4, .35+.65*b); F.put(text("E ＞ V　エネルギーが余る", 32, INK, True), g.X(-2.8), 325, smooth(t, A+1.5, A+2.1)); F.put(text("E ＜ V　エネルギーが足りない", 32, INK, True), g.X(2.2), 325, b)
    g.base(yt=((0, "0"),)); s = path(t, (A+1, -5.6), (A+6.5, 0), (B+.4, 0), (B+4.6, 4.4)); x = np.linspace(-5.6, max(s, -5.59), 500)
    k = smooth(t, B+4.6, B+5.4)
    for e, side in ((-.16, 1), (.16, -1)):
        x2 = np.linspace(-5.6, path(t, (B+4.6, 0), (B+6.6, 4.4)), 500)
        if k: g.line(x2[x2 < 0], f(x2[x2 < 0], e), BAD, .3*k, 2.5); g.line(x2[x2 >= 0], f(x2[x2 >= 0], e), BAD, k, 4, (12, 10))
    g.line(x, f(x, 0), INK, 1, 6)
    F.put(text("発散", 32, BAD, True), g.X(3.1), 395, smooth(t, B+6, B+6.5)); F.put(text("発散", 32, BAD, True), g.X(3.2), 800, smooth(t, B+6, B+6.5)); F.put(text("減衰", 32, INK, True), g.X(3.9), float(g.Y(.17)), smooth(t, B+4, B+4.6))
    for j in range(4):
        v = -(d+j*PI)/K; y = float(f(np.array(v), 0)); a = smooth(t, A+4.6+.3*j, A+5+.3*j) if s > v else 0; F.arrow(float(g.X(v)), float(g.Y(y*.84)), float(g.X(v)), float(g.Y(y*.36)), YE, a)
    F.put(text("0 の線へ戻るように曲がる", 28, YE), g.X(-2.8), 800, smooth(t, A+5.4, A+6)*(1-0*b)); a = smooth(t, B+1.6, B+2.2)
    v = 1.1; y = float(f(np.array(v), 0)); F.arrow(float(g.X(v)), float(g.Y(y+.08)), float(g.X(v)), float(g.Y(y+.5)), YE, a*(1-k)); F.put(text("0 の線から離れるように曲がる", 28, YE), g.X(2.4), float(g.Y(y+.72)), a*(1-k))
    return F.done()


def sc_phi(t):
    F = Frame(); A, B, C = T["c1"], T["c2"], T["c3"]; m = path(t, (B+.6, 1), (B+2.6, 2.5), (B+4.7, 2.5), (B+5.7, 3), (C-.2, 3), (C+.9, 1)); act = 3 if t < B-.2 or t > C+1.2 else 0
    v = path(t, (A+1.2, .02), (A+6.6, 2*PI-.02)) if t < B else path(t, (C+1.5, .02), (C+7.6, 2*PI-.02)); left(F, t, "Φ だけの表示（濃さは一定とした仮の球）", w=(0, 0, 1), cut=0, act=act, val=v, mm=m)
    head(F, "軸のまわりの波 Φ", CF); F.put(math(r"\dfrac{d^2\Phi}{d\varphi^2}=-\,m^2\,\Phi\quad\Rightarrow\quad\Phi=e^{\,i\,m\,\varphi}", 22), GX-60, 220, 1, "l")
    g = g_phi(F, 380, 330, m); ok = abs(m-round(m)) < .004; e = np.cos(2*PI*m)
    if act: g.probe(v); F.dot(float(g.X(v)), 777, col="#FFFFFF", r=13)
    if t > B: F.put(text(f"m = {m:.2f}", 34, INK, True), GX, 325, smooth(t, B, B+.4), "l"); verdict(F, ok, "つながる" if ok else "つながらない", 325, smooth(t, B, B+.4))
    if not ok: F.seg(float(g.X(2*PI))-4, float(g.Y(e)), float(g.X(2*PI))-4, float(g.Y(1)), BAD, 1, 8)
    F.dot(float(g.X(0)), float(g.Y(1))); F.dot(float(g.X(2*PI)), float(g.Y(e)), col=INK if ok else BAD); F.put(text("実線：実部　破線：虚部　帯：位相の色", 24, MU), GX+GW/2, 830); return F.done()


def sc_theta(t):
    F = Frame(); A, B, C, D = T["d1"], T["d2"], T["d3"], T["d4"]; q = WALL(2); l = path(t, (D+.5, 2), (D+2, 2.4), (D+4.4, 2.4), (D+5.6, 2)); ok = abs(l-2) < .004
    v = path(t, (A+1, .6*PI), (A+2.6, PI/2), (A+6.2, .16), (B+.6, .16), (B+3.4, .16), (B+5, q), (C+1.6, q), (C+3, PI/2)); act = 2 if t < D else 0
    az, el = left(F, t, "Θ だけの表示（半径方向は一定とした仮の球）", w=(0, 1, 0), cut=smooth(t, B+4.6, B+6.4), act=act, val=v)
    if t < C:
        a = smooth(t, A+2, A+2.6)*(1-smooth(t, B+4, B+4.8)); p = np.linspace(0, 2*PI, 200); x, y = proj(np.stack([.93*np.sin(v)*np.cos(p), .93*np.sin(v)*np.sin(p), .93*np.cos(v)+0*p], 1), az, el, *CXY, SZ); F.poly(x, y, YE, a, 5); F.put(text("一周の長さ", 28, YE, True), 690, y.mean()-40 if v > .5 else 96, a)
    head(F, "北極から南極への波 Θ", CT); b = smooth(t, B, B+.6)
    F.put(math(r"\dfrac{1}{\sin\theta}\,\dfrac{d}{d\theta}\left(\sin\theta\,\dfrac{d\Theta}{d\theta}\right)=\left[\dfrac{m^2}{\sin^2\theta}-\ell(\ell+1)\right]\Theta", 20), GX-60, 206, 1, "l")
    if b:
        g = Graph(F, GX, 335, GW, 160, (0, PI), (0, 15), b); p = np.linspace(.01, PI-.01, 600); q2 = WALL(l); wa = smooth(t, B+4.2, B+5); g.wall(0, q2, wa); g.wall(PI-q2, PI, wa); g.base(yt=((0, "0"),)); g.line(p, 1/np.sin(p)**2, YE); g.line([0, PI], [l*(l+1)]*2, INK, 1, 3, (12, 9))
        F.put(math(r"m^2/\sin^2\theta", 15, YE), g.X(.52), 366, b, "l"); F.put(text("軸のまわりに必要な分", 24, YE), g.X(.52)+165, 366, b, "l"); F.put(text(f"予算 ℓ(ℓ+1) = {l*(l+1):.1f}", 24, INK), g.X(PI/2)+20, float(g.Y(l*(l+1)))+20, b, "l")
        if act: g.probe(v)
    y0, h = (380+190*b, 330-90*b); g = g_theta(F, y0, h, l, wall=smooth(t, B+4.2, B+5)); c = smooth(t, C+2.6, C+3.1)*(1-smooth(t, D, D+.4))
    if act: g.probe(v)
    g.node(PI/2, c)
    if t > D: F.put(text(f"ℓ = {l:.2f}", 34, INK, True), GX, 535, smooth(t, D, D+.4), "l"); F.put(text("○ 両極で有限" if ok else "× 南極で発散", 32, OK if ok else BAD, True), GX+GW, 535, smooth(t, D, D+.4), "r"); F.put(text("" if ok else "左の3Dは ℓ = 2 のまま", 24, MU), GX+GW/2, 912)
    return F.done()


def sc_rad(t):
    F = Frame(); A, B, C = T["e1"], T["e2"], T["e3"]; n = path(t, (C+.4, 4), (C+1.6, 3.7), (C+3, 3.7), (C+4.2, 4.3), (C+4.7, 4.3), (C+5.9, 4)); ok = abs(n-4) < .002
    v = path(t, (A+1, .5), (A+3.6, RIN), (A+5.2, RIN), (A+6.8, ROUT), (B+1.4, ROUT), (B+3.2, RNODE)); act = 1 if t < C else 0
    left(F, t, "R だけの表示（どの方向も同じとした場合）", w=(1, 0, 0), act=act, val=v)
    head(F, "中心からの距離の波 R", CR); F.put(math(r"\dfrac{u''}{u}=\dfrac{2M}{\hbar^2}\,(V_{\mathrm{eff}}-E),\quad V_{\mathrm{eff}}=-\dfrac{e^2}{4\pi\varepsilon_0 r}+\dfrac{\ell(\ell+1)\hbar^2}{2Mr^2}", 18), GX-60, 206, 1, "l")
    g = Graph(F, GX, 300, GW, 195, (0, B4), (-.105, .06)); r = np.linspace(.05, B4, 900); E = -.5/n**2; i, o = ph.turn(n, 2); g.wall(0, i); g.wall(o, B4); g.base(yt=((0, "0"),)); g.line(r, ph.Veff(r, 2), CR); g.line([0, B4], [E, E], YE, 1, 3, (12, 9))
    F.put(math(r"V_{\mathrm{eff}}", 16), g.X(14), float(g.Y(-.093)), 1, "l"); F.put(text(f"E = −{13.606/n**2:.2f} eV", 26, YE), g.X(19), float(g.Y(E))-24, 1, "l")
    if act: g.probe(v)
    F.put(math(r"u=r\,R", 16), GX, 535, 1, 'l'); g = g_u(F, 570, 240, n)
    if act: g.probe(v)
    g.node(RNODE, smooth(t, B+3, B+3.5)*(1-smooth(t, C, C+.4)))
    if t > C: F.put(text("○ 外側で 0 に収まる" if ok else "× 外側で発散", 32, OK if ok else BAD, True), GX+GW, 535, smooth(t, C, C+.4), "r"); F.put(text("" if ok else "左の3Dは n = 4 のまま", 24, MU), GX+GW/2, 912)
    return F.done()


ROWS = ((r"\rho^2", CR, "中心の穴", "回転が作る壁"), (r"6-\rho", CR, "球の節", "余る範囲での振動"), (r"e^{-\rho/2}", CR, "ぼやけた縁", "エネルギー不足による減衰"), (r"\sin\theta", CT, "軸の穴", "軸の近くの短い一周"), (r"\cos\theta", CT, "赤道の節", "残ったうねり"), (r"e^{\,i\,\varphi}", CF, "色の一巡", "一周してつながる条件"))
HIT = (4.0, 5.0, 6.0, 7.1, 8.0, 9.0)
def sc_mul(t):
    F = Frame(); T1, T2, T3, T4 = (T[k] for k in ("f1", "f2", "f3", "f4")); w = (1, smooth(t, T2+.8, T2+3.4), smooth(t, T3+.5, T3+2.6)); j = sum(t > T4+h for h in HIT)-1
    act, val = ((0, 0), (1, RIN), (1, RNODE), (1, ROUT), (2, WALL(2)), (2, PI/2), (3, path(t, (T4+HIT[5], .02), (T4+HIT[5]+2.2, 2*PI-.02))))[j+1]
    if t > T4+HIT[5]+2.3: act = 0
    left(F, t, w=w, act=act, val=val); F.put(math(r"\psi_{4,2,1}\;\propto\;\rho^2\,(6-\rho)\,e^{-\rho/2}\,\sin\theta\,\cos\theta\,e^{\,i\,\varphi}", 24), 1410, 100, smooth(t, T3+1.6, T3+2.4)); F.put(math(r"\rho=\dfrac{2r}{4a_0}", 16, MU), 1410, 178, smooth(t, T1+.5, T1+1))
    for x, s in ((1010, "数式"), (1220, "形"), (1450, "理由")): F.put(text(s, 26, MU), x, 246, smooth(t, T1+.5, T1+1), "l")
    for i, (tex, col, a_, b_) in enumerate(ROWS):
        a = smooth(t, *((T1+1+.6*i, T1+1.6+.6*i) if i < 3 else (T2+1+.8*(i-3), T2+1.6+.8*(i-3)) if i < 5 else (T3+.8, T3+1.4))); y = 312+i*100
        if i == j and t < T4+HIT[5]+2.3: F.rect(985, y-45, 880, 90, "#FFFFFF", .13*smooth(t, T4+HIT[i], T4+HIT[i]+.25), 12)
        F.rect(985, y-32, 8, 64, col, a, 4); F.put(math(tex, 24), 1018, y, a, "l"); F.put(text(a_, 34, INK, True), 1220, y, a, "l"); F.put(text(b_, 28, MU), 1450, y, a, "l")
    return F.done()


TILES = ((0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 3))
def sc_sum(t):
    F = Frame(); A, B = T["g1"], T["g2"]; az, el = cam(t); k = smooth(t, B-.5, B+.4)
    if k < 1:
        F.put(text("n = 4 なら、うねりの総数は n − 1 = 3", 42, INK, True), W/2, 66)
        for i, (l, m) in enumerate(TILES):
            a = smooth(t, A+.3+.45*i, A+.9+.45*i); x, y = 60+i % 3*610, 118+i//3*405
            if a <= 0: continue
            F.paste(solid(370, az, el, 4, l, m), x, y, a); F.put(text(f"ℓ = {l}　m = {m}", 30, INK, True), x+480, y+80, a); bl = [(CR, "球の節")]*(3-l)+[(CT, "円錐の節")]*(l-m)+[(CF, "色の一巡")]*m
            for j, (c, s) in enumerate(bl): b = smooth(t, A+3.4+.5*j, A+3.8+.5*j)*a; F.rect(x+390, y+120+j*62, 180, 54, c, b, 9); F.put(text(s, 26, "#0B0B10", True), x+480, y+149+j*62, b)
    if k > 0:
        F.rect(0, 0, W, H, "#0B0B10", k); F.paste(solid(SZ, az, el), 510, CXY[1]-SZ/2, k); e = smooth(t, END-4.4, END-3.7); F.rect(0, 0, W, H, "#0B0B10", .82*e)
        if k < 1: F.q = [(p, x, y, a*(1-k)) for p, x, y, a in F.q]
        F.put(text("形 ＝ 曲がり方の規則 ＋ 破綻しない条件", 62, INK, True), W/2, 440, e)
        F.put(text("音声　VOICEVOX:玄野武宏\n水素原子・非相対論・スピンなしの場合。m が決まった状態を描いており、実数の p 軌道・d 軌道の図とは形が異なります", 26, MU), W/2, 620, e)
    return F.done()


SH = [(0, sc_open), (T["b1"]-.6, sc_rule), (T["c1"]-.6, sc_phi), (T["d1"]-.6, sc_theta), (T["e1"]-.6, sc_rad), (T["f1"]-.6, sc_mul), (T["g1"]-.6, sc_sum)]


@lru_cache(4)
def sub(s):
    from PIL import ImageFilter
    a = text(s, 38).getchannel("A"); b = Image.new("L", (a.width+60, a.height+60)); b.paste(a, (30, 30)); return tint(b.filter(ImageFilter.GaussianBlur(7)).point(lambda v: min(255, v*3)), "#04060C"), text(s, 38)


def frame(t):
    i = max(k for k, (s, _) in enumerate(SH) if s <= t); s, f = SH[i]; im = f(t)
    if i and t < s+.6: im = Image.blend(SH[i-1][1](t), im, smooth(t, s, s+.6))
    for k, st in T.items():
        if st-.05 <= t < st+DUR[k]+GAP-.1:
            for el in sub(SUBS[k]): im.paste(el, (int(W/2-el.width/2), int(1002-el.height/2)), el)
    v = smooth(t, 0, .5)*(1-smooth(t, END-.7, END-.05)); return Image.eval(im, lambda p: int(p*v)) if v < 1 else im


if __name__ == "__main__":
    if sys.argv[1] == "still":
        import time
        ims = []
        for s in sys.argv[3:]:
            k, d = s.split("+"); t0 = time.time(); ims.append(frame((END if k == "END" else T[k])+float(d))); print(s, f"{(time.time()-t0)*1000:.0f}ms")
        S = Image.new("RGB", (960*2, 540*-(-len(ims)//2)))
        for i, im in enumerate(ims): S.paste(im.resize((960, 540), Image.LANCZOS), (i % 2*960, i//2*540))
        S.save(sys.argv[2])
    else:
        i, n = int(sys.argv[2]), int(sys.argv[3]); K = int(END*FPS); a, b = K*i//n, K*(i+1)//n
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                              "-preset", "veryfast", "-crf", "17", "-threads", "1", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k/FPS).tobytes())
        p.stdin.close(); raise SystemExit(p.wait())
