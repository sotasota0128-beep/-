"""全シーン共通の配色・部品・ナレーション同期。"""
import json
from pathlib import Path
import numpy as np
from manim import *
from script import SCRIPT

HERE = Path(__file__).parent
DUR = json.loads((HERE / "build" / "durations.json").read_text())
SUB = {k: s for lines in SCRIPT.values() for k, s, _ in lines}

BG, FG, MUTE = "#0F1522", "#E9EDF3", "#8D9AAE"
CR, CP, CL, CF, CY = "#5FB0F0", "#F5A65B", "#7EDB95", "#F0647C", "#FFD166"  # r, p, L, F, 強調
FONT = "Noto Sans CJK JP"
config.background_color = BG

tpl = TexTemplate()
tpl.add_to_preamble(r"""
\usepackage{bm}\usepackage{xcolor}
\definecolor{cr}{HTML}{5FB0F0}\definecolor{cp}{HTML}{F5A65B}\definecolor{cl}{HTML}{7EDB95}
\definecolor{cf}{HTML}{F0647C}\definecolor{cy}{HTML}{FFD166}\definecolor{cm}{HTML}{8D9AAE}
\newcommand{\R}{\textcolor{cr}{\bm r}}\newcommand{\Pp}{\textcolor{cp}{\bm p}}
\newcommand{\LL}{\textcolor{cl}{\bm L}}\newcommand{\F}{\textcolor{cf}{\bm F}}
\newcommand{\n}{\textcolor{cy}{\bm n}}\newcommand{\A}{\textcolor{cy}{\bm a}}
\newcommand{\hR}{\textcolor{cr}{\hat{\bm r}}}\newcommand{\hP}{\textcolor{cp}{\hat{\bm p}}}
\newcommand{\hL}{\textcolor{cl}{\hat{\bm L}}}
\newcommand{\Lx}{\textcolor{cl}{L_x}}\newcommand{\Ly}{\textcolor{cl}{L_y}}\newcommand{\Lz}{\textcolor{cl}{L_z}}
\newcommand{\hLx}{\textcolor{cl}{\hat L_x}}\newcommand{\hLy}{\textcolor{cl}{\hat L_y}}
\newcommand{\hLz}{\textcolor{cl}{\hat L_z}}\newcommand{\hLsq}{\textcolor{cl}{\hat{\bm L}{}^2}}
\newcommand{\hLpm}{\textcolor{cl}{\hat L_\pm}}\newcommand{\hLmp}{\textcolor{cl}{\hat L_\mp}}
\newcommand{\hLp}{\textcolor{cl}{\hat L_+}}\newcommand{\hLm}{\textcolor{cl}{\hat L_-}}
""")


def eq(tex, size=40):
    # color=None: LaTeX 側の \textcolor をそのまま使う
    """tex は文字列か、(左辺, 右辺) のような組。組にすると cont() で等号を揃えられる。"""
    m = MathTex(*((tex,) if isinstance(tex, str) else tex), tex_template=tpl, font_size=size, color=None)
    for s in m.family_members_with_points():
        if s.get_fill_color().to_hex().upper() in ("#000000", "#FFFFFF"):
            s.set_color(FG)
    return m


def cont(first, *rest):
    """rest の各式の左端を、first の右辺 (first[1]) の左端に揃える。"""
    for r in rest:
        r.align_to(first[1], LEFT)
    return first


def jp(text, size=28, color=FG, weight="NORMAL"):
    return MarkupText(text, font=FONT, font_size=size, color=color, weight=weight)


def stack(*mobs, buff=0.4, at=None, left=True):
    g = VGroup(*mobs).arrange(DOWN, buff=buff, **({"aligned_edge": LEFT} if left else {}))
    return g.move_to(at) if at is not None else g


def box(m, color=CY, buff=0.2):
    return SurroundingRectangle(m, color=color, buff=buff, corner_radius=0.1, stroke_width=3)


def vec(a, b, color, w=6):
    return Arrow(a, b, buff=0, color=color, stroke_width=w, max_tip_length_to_length_ratio=0.25, tip_length=0.24)


class Later:
    """再生直前にアニメーションを生成する。同じ対象の .animate を1回の say に複数並べると
    目標値 (mobject.target) が共有されて上書きされるため、2回以上動かす対象にはこれを使う。"""
    def __init__(self, fn):
        self.fn = fn


def to(tracker, value, t, rate=linear):
    return Later(lambda: tracker.animate(run_time=t, rate_func=rate).set_value(value))


class Cam:
    """3次元座標を画面へ平行投影する (az: 方位角, el: 仰角)。"""
    def __init__(self, az=-60, el=22, scale=1.0, origin=ORIGIN):
        self.az, self.el, self.s, self.o = az * DEGREES, el * DEGREES, scale, np.array(origin, float)

    def __call__(self, v):
        x, y, z = v
        ca, sa, ce, se = np.cos(self.az), np.sin(self.az), np.cos(self.el), np.sin(self.el)
        return self.o + self.s * np.array([-sa*x + ca*y, -se*(ca*x + sa*y) + ce*z, 0])

    def depth(self, v):
        x, y, z = v
        return np.cos(self.el)*(np.cos(self.az)*x + np.sin(self.az)*y) + np.sin(self.el)*z

    def curve(self, f, t0, t1, n=90, close=False, **kw):
        m = VMobject(**kw).set_points_as_corners([self(f(t)) for t in np.linspace(t0, t1, n)])
        return m


class Base(Scene):
    def setup(self):
        self.sub, self.head, self.log = None, None, []

    def header(self, text):
        t = jp(text, 32, FG, "BOLD").to_corner(UL, buff=0.35)
        bar = Rectangle(width=0.09, height=0.42, fill_color=CY, fill_opacity=1, stroke_width=0).next_to(t, LEFT, buff=0.14)
        self.head = VGroup(bar, t).to_corner(UL, buff=0.35)
        self.play(FadeIn(self.head, shift=RIGHT*0.2), run_time=0.6)

    def say(self, key, *steps, gap=0.45):
        """字幕と音声を出し、steps を順に再生して、音声の残りを待つ。数値は待ち時間。"""
        t0 = self.renderer.time
        if self.sub:
            self.remove(self.sub)
        lines = VGroup(*[jp(s, 27) for s in SUB[key].split("\n")]).arrange(DOWN, buff=0.14)
        self.sub = lines.move_to([0, -3.38, 0]).set_z_index(100)
        assert lines.width < 13.6, (key, lines.width)
        self.add(self.sub)
        self.add_sound(str(HERE / "build" / "audio" / f"{key}.wav"))
        mk = lambda s: s.fn() if isinstance(s, Later) else s
        for s in steps:
            s = [mk(q) for q in s] if isinstance(s, (tuple, list)) else mk(s)
            if isinstance(s, (int, float)):
                self.wait(s)
            elif isinstance(s, list):
                self.play(*s)
            else:
                self.play(s)
        rest = DUR[key] + gap - (self.renderer.time - t0)
        if rest < -0.05:
            print(f"OVERRUN {key} {-rest:.2f}s")
        if rest > 0.04:
            self.wait(rest)
        self.log.append((key, t0, t0 + DUR[key]))

    def wipe(self, *keep, t=0.5):
        ks = {self.head, self.sub, *keep}
        ms = [m for m in self.mobjects if m not in ks]
        for m in ms:
            m.clear_updaters()
        if ms:
            self.play(*[FadeOut(m) for m in ms], run_time=t)

    def tear_down(self):
        d = HERE / "build" / "times"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{type(self).__name__}.json").write_text(json.dumps({"log": self.log, "end": self.renderer.time}))
