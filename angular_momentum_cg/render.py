"""時刻 t のコマを描く。使い方:
  python render.py still out.png t1 t2 ...   指定時刻の一覧画像
  python render.py chunk i N out.mp4         全体を N 分割した i 番目を書き出す
"""
import io, json, subprocess, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from math import factorial, lgamma
from scipy.special import genlaguerre
import moderngl
from PIL import Image, ImageDraw, ImageFont
import shaders
from script import SCRIPT

HERE = Path(__file__).parent; FPS, W, H = 24, 1920, 1080
DUR = json.loads((HERE/"build/durations.json").read_text()); LINES = SCRIPT["all"]
GAP, T, t = 0.55, {}, 3.2
for k, *_ in LINES:
    if k in ("b1", "c1", "d1", "e1", "f1", "g1"): t += 0.5     # 場面転換の間
    T[k] = t; t += DUR[k] + GAP
END = t + 4.2
SUBS = {k: s for k, s, _ in LINES}
CY, CL, CP, CR, MU = "#FFD166", "#7EDB95", "#F5A65B", "#6FB8F5", "#9AA7BC"

ctx = moderngl.create_standalone_context(backend="egl", libgl="libGL.so.1", libegl="libEGL.so.1")
VS = "#version 330\nin vec2 p;void main(){gl_Position=vec4(p,0,1);}"
quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
P = {n: ctx.program(vertex_shader=VS, fragment_shader=getattr(shaders, n).strip()) for n in ("PLANET", "CLOUD", "RING", "PACKET")}
VAO = {n: ctx.vertex_array(p, [(quad, "2f", "p")]) for n, p in P.items()}


@lru_cache(4)
def fbo(w, h): return ctx.simple_framebuffer((w, h), 3)


def smooth(t, a, b):
    x = np.clip((t-a)/(b-a), 0, 1); return float(x*x*(3-2*x))


def fade(t, a, b, d=0.5): return smooth(t, a, a+d)*(1-smooth(t, b-d, b))


class Cam:
    def __init__(s, az, el, dist, fov=36, tgt=(0, 0, 0), shift=(0, 0)):
        a, e = np.radians(az), np.radians(el); s.ro = np.array(tgt)+dist*np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
        s.f = np.array(tgt)-s.ro; s.f /= np.linalg.norm(s.f); s.r = np.cross(s.f, [0, 0, 1]); s.r /= np.linalg.norm(s.r); s.u = np.cross(s.r, s.f)
        s.foc = 0.5/np.tan(np.radians(fov)/2); s.shift = shift   # shift: 画面高さを1とした平行移動

    def px(s, p):
        """3次元点 -> 1920x1080 の画素座標"""
        d = np.array(p, float)-s.ro; z = d@s.f
        return ((d@s.r)*s.foc/z+s.shift[0])*H+W/2, H/2-((d@s.u)*s.foc/z+s.shift[1])*H


def draw(name, cam, w, h, vp=None, **un):
    """vp=(x,y,w,h): タイル描画の範囲 (描画解像度の画素)。"""
    f = fbo(w, h); f.use(); x, y, vw, vh = vp or (0, 0, w, h); ctx.viewport = (x, y, vw, vh); p = P[name]
    un.update(res=(vw, vh), off=(x+cam.shift[0]*vh, y+cam.shift[1]*vh), ro=tuple(cam.ro), foc=cam.foc)
    p["cam"].write(np.array([cam.r, cam.u, cam.f], "f4").tobytes())
    for k, v in un.items():
        if k in p: p[k].value = v
    VAO[name].render(moderngl.TRIANGLE_STRIP); return f


def grab(f):
    w, h = f.size; im = Image.frombytes("RGB", (w, h), f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM)
    return im if (w, h) == (W, H) else im.resize((W, H), Image.BICUBIC)


# ---------- 波動関数の定数 ----------
@lru_cache(None)
def state(n, l, m):
    """動径部分の多項式係数と |ψ|² の最大値 (規格化用)。"""
    c = genlaguerre(n-l-1, 2*l+1).coeffs[::-1]; c = np.pad(c, (0, 4-len(c)))
    rho = np.linspace(0, 40, 8001); R = rho**l*np.exp(-rho/2)*sum(a*rho**k for k, a in enumerate(c))
    u = np.linspace(0, np.pi, 2001); C, S = np.cos(u), np.sin(u); am = abs(m)
    A = {(0, 0): C*0+1, (1, 0): C, (1, 1): S, (2, 0): (3*C*C-1)/2, (2, 1): S*C, (2, 2): S*S,
         (3, 0): C*(5*C*C-3)/2, (3, 1): S*(5*C*C-1), (3, 2): S*S*C, (3, 3): S**3}[l, am]
    return tuple(c), float((R**2).max()*(A**2).max())


def cloud(cam, w, h, n, l, m, scale, vp=None, colr=1., gain=5., gam=1.3, Rb=2.2, slab=0., axis=0., nuc=1., stars=.6, tr=(0, 0, 0, 0)):
    c, nm = state(n, l, m)
    return draw("CLOUD", cam, w, h, vp, l=l, m=m, nq=float(n), scale=scale, lag=c, norm=nm, gam=gam, gain=gain, colr=colr, Rb=Rb, slab=slab, axis=axis, nuc=nuc, stars=stars, tr=tr)


N0, RG, PG = 100, np.linspace(.6, 1.45, 96), np.linspace(0, 2*np.pi, 1024, endpoint=False)
NS = np.arange(N0-9, N0+10)
_r = RG*N0**2
RN = np.array([np.exp(.5*((2*n+1)*np.log(2/n)-lgamma(2*n+1))+(n-1)*np.log(_r)-_r/n) for n in NS])
tex = ctx.texture((1024, 96), 1, dtype="f4"); tex.repeat_x, tex.repeat_y = True, False


def packet_density(sig, tau):
    """円軌道状態 l=m=n-1 の重ね合わせ。tau は古典周期 2πn0³ を単位とした時刻。"""
    c = np.exp(-(NS-N0)**2/(4*max(sig, 1e-2)**2)); c /= np.sqrt((c**2).sum())
    ph = np.exp(1j*((NS-1)[:, None]*PG+(1/(2*NS**2)*2*np.pi*N0**3*tau)[:, None]))
    return np.abs(np.einsum("n,nr,np->rp", c, RN, ph))**2


SIG = 1.8    # 重ね合わせる n の広がり (標準偏差)
PMAX = packet_density(SIG, 0).max()


# ---------- 2次元の重ね描き ----------
@lru_cache(None)
def font(size, bold=False): return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular"), size, index=0)


@lru_cache(256)
def text(s, size, color="#EDF1F7", bold=False):
    f = font(size, bold); ls = s.split("\n"); bs = [f.getbbox(x) for x in ls]; lh = int(size*1.42)
    w = max(b[2] for b in bs)+16; im = Image.new("L", (w, lh*len(ls)+12), 0); d = ImageDraw.Draw(im)
    for i, x in enumerate(ls): d.text(((w-bs[i][2])/2, i*lh), x, font=f, fill=255)
    return tint(im, color)


def tint(a, color):
    im = Image.new("RGBA", a.size, color); im.putalpha(a); return im


@lru_cache(64)
def math(s, size, color="#EDF1F7"):
    from matplotlib import mathtext, rcParams
    from matplotlib.font_manager import FontProperties
    rcParams["mathtext.fontset"] = "cm"; b = io.BytesIO()
    mathtext.math_to_image(f"${s}$", b, prop=FontProperties(size=size), dpi=144, format="png", color="black")
    im = Image.open(b).convert("L"); return tint(im.point(lambda v: 255-v), color)


def put(im, el, x, y, a=1., anchor="c"):
    if a <= .004: return
    if a < 1: el = el.copy(); el.putalpha(el.getchannel("A").point(lambda v: int(v*a)))
    x = x-el.width/2 if anchor == "c" else x
    im.paste(el, (int(x), int(y-el.height/2)), el)


def panel(im, x0, y0, x1, y1, a):
    if a <= .004: return
    r = im.crop((x0, y0, x1, y1)); ov = Image.new("RGB", r.size, "#0B1020"); m = Image.new("L", r.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, r.width-1, r.height-1), 22, fill=int(175*a)); r.paste(ov, (0, 0), m); im.paste(r, (x0, y0))


def arrow(im, a, b, color, al, w=7):
    if al <= .01: return
    a, b = np.array(a), np.array(b); lo = np.minimum(a, b)-30; sz = np.abs(a-b)+60; s = 2
    L = Image.new("L", (int(sz[0]*s), int(sz[1]*s)), 0); d = ImageDraw.Draw(L); p, q = (a-lo)*s, (b-lo)*s
    u = (q-p)/max(np.linalg.norm(q-p), 1); n = np.array([-u[1], u[0]]); hd = 26*s
    d.line([tuple(p), tuple(q-u*hd*.8)], fill=255, width=w*s); d.polygon([tuple(q), tuple(q-u*hd+n*hd*.45), tuple(q-u*hd-n*hd*.45)], fill=255)
    L = L.resize((L.width//s, L.height//s), Image.LANCZOS); put(im, tint(L, color), lo[0]+L.width/2, lo[1]+L.height/2, al)


@lru_cache(1)
def wheel():
    """位相の凡例 (シェーダの hue と同じ式)。"""
    s = 420; y, x = np.mgrid[0:s, 0:s]-s/2+.5; r = np.hypot(x, y); a = np.arctan2(-y, x)
    c = .5+.5*np.cos(a[..., None]-np.array([0, 2.1, 4.2])); c = (c*c*(1.6-.6*c)*.97+.03)*[1.05, .92, 1.2]*1.1
    c = np.clip(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14), 0, 1)**(1/2.2)
    al = np.clip(s/2-2-r, 0, 1)*np.clip(r-s*.30, 0, 1)
    return Image.fromarray(np.dstack([c*255, al*255]).astype(np.uint8), "RGBA").resize((140, 140), Image.LANCZOS)


def legend(im, a, x=1760, y=210):
    put(im, wheel(), x, y, a); put(im, text("位相", 28), x, y, a)


# ---------- 場面 ----------
VQ = (1120, 630)    # 体積描画の解像度


def sc_planet(t):
    ang = -1.9+.62*t; cam = Cam(-90+3.5*t*.5, 30-4*smooth(t, 0, 20), 7.2, 34)
    f = draw("PLANET", cam, W, H, time=t, ang=ang, R=2.35); im = grab(f)
    p = 2.35*np.array([np.cos(ang), np.sin(ang), 0]); v = np.array([-np.sin(ang), np.cos(ang), 0])
    a0 = fade(t, T["a1"]+3.6, T["a3"]+4.6); a1 = fade(t, T["a2"]+.3, T["a3"]+1)
    o = cam.px((0, 0, 0)); top = cam.px((0, 0, 1.75))
    arrow(im, cam.px((0, 0, .5)), top, CL, a0, 9); put(im, math(r"\mathbf{L}", 30, CL), top[0]+45, top[1]+10, a0)
    s = p/2.35; arrow(im, cam.px(s*.6), cam.px(s*2.1), CR, a1); q = cam.px(s*1.35); put(im, math(r"\mathbf{r}", 28, CR), q[0], q[1]-34, a1)
    e = cam.px(p+v*1.25); arrow(im, cam.px(p+v*.28), e, CP, a1); put(im, math(r"\mathbf{p}", 28, CP), e[0]+22, e[1]-30, a1)
    panel(im, 1360, 120, 1850, 260, a1); put(im, math(r"\mathbf{L} = \mathbf{r} \times \mathbf{p}", 34), 1605, 190, a1)
    ti = fade(t, -.4, 3.1, .7)
    if ti > 0: im = Image.blend(im, Image.new("RGB", im.size, "#04060C"), .62*ti)
    put(im, text("量子力学の「軌道角運動量」とは何か", 78, bold=True), W/2, 470, ti); put(im, text("波の位相の巻きつき ― CGで見る", 40, CY), W/2, 590, ti)
    return im


def sc_atom(t):
    b1, b3, b4, b5 = T["b1"], T["b3"], T["b4"], T["b5"]
    el = 24+26*smooth(t, b4-1, b4+3); cam = Cam(-90+5*(t-b1), el, 7.6-.6*smooth(t, b1-1, b1+6), 36, shift=(0, .055))
    colr = smooth(t, b3+4.0, b3+6.0); tr = smooth(t, b5+1.5, b5+3)
    im = grab(cloud(cam, *VQ, 2, 1, 1, 2.2, colr=colr, gain=2.6, gam=2.3, Rb=2.5, axis=smooth(t, b4-.5, b4+.7), tr=(.91, 1.15*(t-b5), 1., tr)))
    a = fade(t, b1+2.5, b3-.3); put(im, text("水素原子の状態の一つ（ℓ = 1, m = 1）", 32, MU), W/2, 70, a)
    legend(im, fade(t, b3+4, T["c1"]))
    a = fade(t, b4+.6, b5+.6); panel(im, 90, 170, 610, 330, a); put(im, text("軸を一周すると、位相が 2π 進む", 32), 350, 250, a)
    a = fade(t, b5+2, T["c1"]); panel(im, 90, 150, 640, 350, a)
    put(im, text("雲の形（確率）：止まっている", 32, "#FFD9A0"), 365, 210, a); put(im, text("確率の流れ：回り続ける", 32), 365, 290, a)
    return im


def ring_m(t):
    """(巻き数, 振幅, 切れ目の強調)"""
    c2, c3, c4 = T["c2"], T["c3"], T["c4"]; steps = [(-9, 1), (c2+1.9, 2), (c2+3.3, 3), (c2+4.7, 5), (c4-.3, 2)]
    m, am = 1, 1.
    for s, v in steps:
        if t >= s: m = v
        am = min(am, abs(t-s)/.35 if abs(t-s) < .35 else 1.)
    if t > c4+.8:
        m = 2+.5*smooth(t, c4+.8, c4+2.4)+.5*smooth(t, c4+5.0, c4+6.6)
    return m, .42*(am*am*(3-2*am)), 1-smooth(abs(m-round(m)), 0, .0) if False else float(abs(m-round(m)) > .004)


def sc_ring(t):
    c1, c2, c3, c4 = T["c1"], T["c2"], T["c3"], T["c4"]; m, amp, gap = ring_m(t)
    sh = -.33*smooth(t, c3, c3+1.2)*(1-smooth(t, c4-.6, c4+.4)); az = -62+2.2*(t-c1)
    az = az*(1-smooth(t, c4-.5, c4+.8))-28*smooth(t, c4-.5, c4+.8)
    cam = Cam(az, 30, 6.3, 36, tgt=(0, 0, -.15), shift=(sh, 0))
    im = grab(draw("RING", cam, W, H, mw=float(m), amp=amp, phs=.9*(t-c1)*(t < c4-.3), gap=gap))
    legend(im, fade(t, c1, T["d1"]))
    a = fade(t, c2+.3, c3+.4); mi = int(round(m)); put(im, math(f"m = {mi}", 40, CY), 330, 190, a)
    a = fade(t, c3+.8, c4-.1); panel(im, 1090, 330, 1840, 790, a)
    put(im, text("波長が短いほど、運動量が大きい", 30, MU), 1465, 385, a); put(im, math(r"p = \frac{h}{\lambda}\,,\quad \lambda = \frac{2\pi r}{m}", 34), 1465, 500, a)
    a2 = min(a, smooth(t, c3+4.6, c3+5.4)); put(im, math(r"L_z = r\,p = m\,\hbar", 42, CL), 1465, 640, a2); put(im, text("巻き数が、そのまま角運動量になる", 30, CL), 1465, 735, a2)
    a = fade(t, c4+.5, T["d1"]); col = "#FF7A8C" if gap else CL
    put(im, math(f"m = {m:.2f}", 40, col), 330, 180, a); put(im, text("つながらない" if gap else "つながる", 36, col), 330, 260, a)
    return im


def tiles(t, specs, cams, y0=0.):
    """横一列に並べた雲。specs: cloud() への引数の列。"""
    w, h = VQ; n = len(specs); f = fbo(w, h); f.use(); ctx.viewport = (0, 0, w, h)
    for i, (c, s) in enumerate(zip(cams, specs)):
        x0, x1 = round(w*i/n), round(w*(i+1)/n); cloud(c, w, h, vp=(x0, 0, x1-x0, h), stars=0., **s)
    return grab(f)


def sc_dirs(t):
    d1, d2 = T["d1"], T["d2"]; cam = Cam(-90, 42, 12.2, 36)
    act = [smooth(t, d1+5.4, d1+6), smooth(t, d1+7.0, d1+7.6), smooth(t, d1+3.4, d1+4)]
    sp = [dict(n=2, l=1, m=m, scale=2.3, gain=2.8, gam=2.3, Rb=2.45, axis=.9, tr=(.87, 1.15*(t-d1), float(np.sign(m)), act[i] if m else 0.)) for i, m in enumerate((-1, 0, 1))]
    im = tiles(t, sp, [cam]*3); legend(im, fade(t, d1, T["e1"]), 1800, 130)
    for i, (m, s) in enumerate(((-1, "右回り"), (0, "巻きつきなし"), (1, "左回り"))):
        x = W*(2*i+1)/6; put(im, math(f"m = {m:+d}" if m else "m = 0", 34, CY), x, 190, 1); put(im, text(s, 32), x, 765, act[i])
        put(im, math("L_z = "+("0" if m == 0 else ("+" if m > 0 else "-")+r"\hbar"), 30, CL), x, 840, smooth(t, d2+.4, d2+1))
    a = smooth(t, d2+4.6, d2+5.3); put(im, math(r"|\mathbf{L}| = \sqrt{\ell(\ell+1)}\,\hbar", 32, CL), W/2, 90, a)
    return im


def sc_l2(t):
    d3 = T["d3"]; cam = Cam(-90+3*(t-d3), 26, 13.4, 52)
    sp = [dict(n=3, l=2, m=m, scale=5.0, gain=3.6, gam=1.9, Rb=2.6, axis=.8) for m in range(-2, 3)]
    im = tiles(t, sp, [cam]*5); legend(im, 1, 1800, 130); put(im, math(r"\ell = 2", 40), W/2, 130, 1)
    for i, m in enumerate(range(-2, 3)): put(im, math(f"m = {m:+d}" if m else "m = 0", 32, CY), W*(2*i+1)/10, 800, smooth(t, d3+3.6+.45*i, d3+4.1+.45*i))
    return im


def sc_hole(t):
    e1, e2 = T["e1"], T["e2"]; z = smooth(t, e1+4.2, e1+7); cam = Cam(-90+2.5*(t-e1), 55, 15.5-10.*z, 42, shift=(0, .02))
    sp = [dict(n=4, l=l, m=l, scale=13., gain=9.-3*z, gam=.62+.5*z, slab=.12, Rb=2.75, nuc=.25-.2*z) for l in range(4)]
    im = tiles(t, sp, [cam]*4)
    for l in range(4): put(im, math(rf"\ell = {l}", 36, CY), W*(2*l+1)/8, 230, smooth(t, e1+2+.6*l, e1+2.5+.6*l))
    put(im, text("同じエネルギー（n = 4）の状態を、赤道面で切った断面。暗い部分は明るさを強調", 26, MU), W/2, 850, fade(t, e1+1, e2))
    put(im, text("中心付近を拡大", 28, MU), W/2, 850, smooth(t, e2, e2+.5))
    a = smooth(t, e2+1, e2+2); panel(im, 330, 50, 1590, 185, a)
    put(im, math(r"H = \frac{p_r^2}{2M}\;+", 32), 500, 115, a); put(im, math(r"\frac{L^2}{2Mr^2}", 34, CL), 712, 115, a); put(im, math(r"+\;V(r)", 32), 900, 115, a)
    put(im, text("緑の項：回る運動エネルギー", 32, CL), 1300, 115, a)
    return im


def sc_packet(t):
    f1, f2 = T["f1"], T["f2"]; cam = Cam(-90+2*(t-f1), 34, 8.0, 34); s0 = f1+2.2
    sig = SIG*smooth(t, s0, s0+3.2); tau = max(0, t-s0-1.2)*.08
    tex.write((packet_density(sig, tau)/PMAX).astype("f4").tobytes()); tex.use(0)
    im = grab(draw("PACKET", cam, *VQ, L0=float(N0-1), r0=float(RG[0]), r1=float(RG[-1]), Rp=2.3, gain=13.))
    put(im, text("水素原子の n = 100 前後の状態（m = n − 1）の重ね合わせ", 30, MU), W/2, 80, fade(t, f1+2, T["g1"])); return im


def sc_last(t):
    g = T["g1"]; cam = Cam(-90+6*(t-g), 48, 7.4, 36, shift=(0, .055))
    im = grab(cloud(cam, *VQ, 3, 2, 2, 4.2, gain=2.8, gam=2.0, Rb=2.7, axis=1., tr=(1.43, 1.3*(t-g), 1., smooth(t, g+1, g+2))))
    e = END-4.0; a = smooth(t, e, e+.6)
    if a: im = Image.blend(im, Image.new("RGB", im.size, "#0A0D18"), .82*a)
    put(im, text("軌道角運動量 ＝ 波の位相の巻きつき", 66, CY, True), W/2, 440, a)
    put(im, text("音声　VOICEVOX:玄野武宏\nスピンは波の巻きつきでは表せない別の角運動量で、この動画では扱っていません", 28, MU), W/2, 620, a)
    return im


SH = [(0, sc_planet), (T["b1"]-.7, sc_atom), (T["c1"]-.5, sc_ring), (T["d1"]-.5, sc_dirs), (T["d3"]-.4, sc_l2), (T["e1"]-.5, sc_hole), (T["f1"]-.5, sc_packet), (T["g1"]-.5, sc_last)]


def frame(t):
    i = max(k for k, (s, _) in enumerate(SH) if s <= t); s, f = SH[i]; im = f(t); X = 1.1 if i == 1 else .7
    if i and t < s+X: im = Image.blend(SH[i-1][1](t), im, smooth(t, s, s+X))
    for k, st in T.items():
        if st-.05 <= t < st+DUR[k]+GAP-.1:
            el = text(SUBS[k], 38); y = 980
            put(im, sub_shadow(SUBS[k]), W/2, y+2); put(im, el, W/2, y)
    v = smooth(t, 0, .6)*(1-smooth(t, END-.7, END-.05))
    return Image.eval(im, lambda p: int(p*v)) if v < 1 else im


@lru_cache(8)
def sub_shadow(s):
    from PIL import ImageFilter
    a = text(s, 38).getchannel("A"); b = Image.new("L", (a.width+60, a.height+60)); b.paste(a, (30, 30))
    return tint(b.filter(ImageFilter.GaussianBlur(7)).point(lambda v: min(255, v*3)), "#04060C")


if __name__ == "__main__":
    if sys.argv[1] == "still":
        import time
        ims = []
        for s in sys.argv[3:]:
            t = T[s.split("+")[0]]+float(s.split("+")[1]) if "+" in s else float(s); t0 = time.time(); im = frame(t); print(s, f"{t:.1f}s", f"{(time.time()-t0)*1000:.0f}ms"); ims.append(im)
        if len(ims) == 1: ims[0].save(sys.argv[2])
        else:
            S = Image.new("RGB", (960*2, 540*-(-len(ims)//2)))
            for i, im in enumerate(ims): S.paste(im.resize((960, 540), Image.LANCZOS), (i % 2*960, i//2*540))
            S.save(sys.argv[2])
    else:
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = int(END*FPS); a, b = N*i//n, N*(i+1)//n
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                              "-preset", "veryfast", "-crf", "17", "-threads", "1", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k/FPS).tobytes())
        p.stdin.close(); raise SystemExit(p.wait())
