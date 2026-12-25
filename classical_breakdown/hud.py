"""文字と2次元グラフの重ね描き。"""
import io
from functools import lru_cache
import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFont
W, H, PI = 1920, 1080, np.pi
INK, MU, CR, CT, BAD, OK, YE = "#EFEFEF", "#B4B9C8", "#5AA9FF", "#FF9A4D", "#FF6B6B", "#8FE3B0", "#FFD166"
BG = (8, 10, 18)
def smooth(t, a, b): x = np.clip((t-a)/(b-a), 0, 1); return float(x*x*(3-2*x))
def rgb(c): return tuple(int(c[i:i+2], 16)/255 for i in (1, 3, 5))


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
    def __init__(s, rgb):
        s.a = np.zeros((H, W, 4), "u1"); s.a[..., :3] = rgb[..., ::-1]; s.sf = cairo.ImageSurface.create_for_data(s.a, cairo.FORMAT_RGB24, W, H); s.c = cairo.Context(s.sf); s.q = []
        s.c.set_line_join(cairo.LINE_JOIN_ROUND); s.c.set_line_cap(cairo.LINE_CAP_ROUND)

    def paste(s, im, x, y, a=1.):
        h, w = im.shape[:2]; x, y = int(x), int(y); y0, y1 = max(0, y), min(H, y+h); x0, x1 = max(0, x), min(W, x+w); s.sf.flush(); D = s.a[y0:y1, x0:x1, :3]; S = im[y0-y:y1-y, x0-x:x1-x, ::-1]
        D[:] = S if a >= 1 else (D*(1-a)+S*a).astype("u1"); s.sf.mark_dirty()

    def put(s, el, x, y, a=1., anchor="c"):
        if a > .004: s.q.append((el, x-(el.width/2 if anchor == "c" else el.width if anchor == "r" else 0), y-el.height/2, a))

    def card(s, x, y, w, h, a=1.): s.rect(x, y, w, h, "#05070F", .72*a, 18)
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


