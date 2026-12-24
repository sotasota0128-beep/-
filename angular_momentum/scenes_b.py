"""後半: 交換関係・固有値・球面調和関数・古典極限・まとめ。"""
from scipy.special import sph_harm_y
from common import *


class S05(Base):
    def construct(self):
        self.header("4. 交換関係と不確定性")
        d = stack(eq((r"[\hLx,\hLy]", r"= [\hat y\hat p_z - \hat z\hat p_y,\ \hat z\hat p_x - \hat x\hat p_z]"), 42),
                  eq(r"= \hat y\,[\hat p_z,\hat z]\,\hat p_x + \hat x\,[\hat z,\hat p_z]\,\hat p_y", 42),
                  eq(r"= i\hbar\,(\hat x\hat p_y - \hat y\hat p_x)", 42), buff=0.35, at=[-1.0, 1.3, 0])
        cont(d[0], d[1], d[2])
        n1 = eq(r"[\hat z,\hat p_z]=i\hbar", 38).set_color(CY).move_to([5.0, d[1].get_y(), 0])
        self.say("5a", Write(d[0], run_time=1.5), 0.6, Write(d[1], run_time=1.8), FadeIn(n1))
        r = VGroup(eq(r"[\hLx,\hLy]=i\hbar\hLz", 44), eq(r"[\hLy,\hLz]=i\hbar\hLx", 44), eq(r"[\hLz,\hLx]=i\hbar\hLy", 44)).arrange(RIGHT, buff=0.6).move_to([0, -0.75, 0])
        cl = eq(r"\{\Lx,\Ly\} = \Lz \quad\longrightarrow\quad \tfrac{1}{i\hbar}[\hLx,\hLy] = \hLz", 36).move_to([0, -2.0, 0])
        self.say("5b", Write(d[2]), Write(r, run_time=1.6), Create(box(r, CL)), FadeIn(cl))
        self.wipe()
        u = eq(r"\Delta L_x\,\Delta L_y \;\geq\; \frac{\hbar}{2}\left|\langle \hLz\rangle\right|", 54).move_to([0, 1.3, 0])
        w = eq(r"\Lx \qquad \Ly \qquad \Lz", 56).move_to([0, -0.7, 0])
        wx = jp("すべて同時に確定することはない（L = 0 を除く）", 28, CF).move_to([0, -1.8, 0])
        self.say("5c", FadeIn(u), 1.4, FadeIn(w), 1.8, [Create(box(w, CF)), FadeIn(wx)])
        self.wipe()
        a = eq(r"[\hLsq,\hat L_i] = 0\quad (i=x,y,z)", 54).move_to([0, 2.0, 0])
        b = eq(r"[\hLsq,\hLz] = [\hLx^2,\hLz]+[\hLy^2,\hLz] = -i\hbar(\hLx\hLy+\hLy\hLx)+i\hbar(\hLy\hLx+\hLx\hLy)=0", 36).move_to([0, 0.7, 0])
        self.say("5d", Write(a), Create(box(a, CL)), Write(b, run_time=1.8))
        e = stack(eq(r"\hLsq\,\psi = \hbar^2\lambda\,\psi", 52), eq(r"\hLz\,\psi = \hbar m\,\psi", 52), buff=0.4, at=[0, -1.4, 0])
        self.say("5e", 3.6, Write(e[0]), Write(e[1]), Create(box(e)))
        self.wipe(self.sub)


class S06(Base):
    def construct(self):
        self.header("5. L<sub>z</sub> の固有値")
        a = eq(r"-i\hbar\,\frac{d\Phi}{d\varphi} = \hbar m\,\Phi", 52).move_to([-3.2, 1.5, 0])
        ar = Arrow([-0.6, 1.5, 0], [0.8, 1.5, 0], color=CY, buff=0)
        b = eq(r"\Phi(\varphi) = C\,e^{im\varphi}", 52).move_to([3.4, 1.5, 0])
        self.say("6a", 1.2, Write(a), 2.2, GrowArrow(ar), Write(b))
        c = eq(r"\Phi(\varphi+2\pi) = \Phi(\varphi)", 48).move_to([0, 0.0, 0])
        d = eq(r"e^{2\pi i m} = 1 \;\Longleftrightarrow\; m = 0,\,\pm1,\,\pm2,\,\dots", 48).move_to([0, -1.4, 0])
        self.say("6b", 1.2, Write(c), 2.4, Write(d), Create(box(d)))
        self.wipe()
        O = np.array([-4.3, -0.1, 0]); m = ValueTracker(2.0); t = np.linspace(0, TAU, 240)
        bad = lambda: abs(m.get_value()-round(m.get_value())) > 0.012
        def ringpic():
            mv = m.get_value(); rr = 1.65 + 0.5*np.cos(mv*t); col = CF if bad() else CL
            pts = [O+rr[i]*np.array([np.cos(t[i]), np.sin(t[i]), 0]) for i in range(240)]
            g = VGroup(DashedVMobject(Circle(1.65, color=MUTE, stroke_width=1.5).move_to(O), 60),
                       VMobject(stroke_color=col, stroke_width=5).set_points_as_corners(pts))
            if bad():
                g.add(Line(pts[-1], pts[0], color=CY, stroke_width=5), Dot(pts[0], 0.08, color=CY), Dot(pts[-1], 0.08, color=CY))
            return g
        ax = Axes(x_range=[0, TAU, PI], y_range=[-1.3, 1.3, 1], x_length=6.2, y_length=2.4, axis_config=dict(color=MUTE, stroke_width=2, include_ticks=False), tips=False).move_to([3.0, -0.9, 0])
        def plot():
            mv = m.get_value(); col = CF if bad() else CL
            g = VGroup(ax.plot(lambda x: np.cos(mv*x), x_range=[0, TAU, 0.03], color=col, stroke_width=5),
                       Dot(ax.c2p(0, 1), 0.09, color=CY), Dot(ax.c2p(TAU, np.cos(mv*TAU)), 0.09, color=CY))
            return g
        labs = VGroup(eq("0", 30).next_to(ax.c2p(0, -1.3), DOWN, buff=0.1), eq(r"2\pi", 30).next_to(ax.c2p(TAU, -1.3), DOWN, buff=0.1),
                      eq(r"\mathrm{Re}\,e^{im\varphi}", 34).next_to(ax.c2p(0, 1.3), UP, buff=0.12).shift(RIGHT*0.5),
                      DashedLine(ax.c2p(TAU, -1.3), ax.c2p(TAU, 1.3), color=MUTE, stroke_width=2))
        num = always_redraw(lambda: VGroup(eq("m =", 50), DecimalNumber(m.get_value(), num_decimal_places=2, font_size=50, color=CF if bad() else CL),
                                           jp("つながらない" if bad() else "閉じる", 28, CF if bad() else CL)).arrange(RIGHT, buff=0.25).move_to([3.0, 2.0, 0]))
        self.add(ax, labs, always_redraw(ringpic), always_redraw(plot), num)
        self.say("6c", 1.0, to(m, 2.5, 2.4, smooth), 1.2, to(m, 3.0, 1.8, smooth), 0.8, to(m, 4.0, 1.2, smooth))
        self.wipe()
        z = Line([-3.6, -2.2, 0], [-3.6, 2.6, 0], color=MUTE, stroke_width=4)
        tk = VGroup(*[VGroup(Line([-3.95, y, 0], [-3.25, y, 0], color=CL, stroke_width=6), eq(s, 36).next_to([-3.2, y, 0], RIGHT, buff=0.15))
                      for y, s in zip(np.linspace(-1.8, 2.2, 5), [r"-2\hbar", r"-\hbar", "0", r"\hbar", r"2\hbar"])])
        e = eq(r"\Lz = \hbar m,\quad m\in\mathbb{Z}", 56).move_to([2.6, 0.9, 0])
        f = jp("角度の周期性  →  整数の量子数", 30, CY).move_to([2.6, -0.6, 0])
        self.say("6d", [Create(z), LaggedStart(*[FadeIn(k) for k in tk], lag_ratio=0.15, run_time=1.4)], Write(e), 0.8, FadeIn(f), Create(box(e, CL)))
        self.wipe(self.sub)


class S07(Base):
    def construct(self):
        self.header("6. L² の固有値 ― 昇降演算子")
        X = 2.9
        a = eq(r"\hLpm = \hLx \pm i\hLy", 50).move_to([X, 2.0, 0])
        b = stack(eq(r"[\hLsq,\hLpm] = 0", 40), eq(r"[\hLz,\hLpm] = \pm\hbar\hLpm", 40), buff=0.3).next_to(a, DOWN, buff=0.4)
        ys = np.linspace(-1.9, 2.2, 5); x0 = -4.4
        rung = VGroup(*[Line([x0-0.9, y, 0], [x0+0.9, y, 0], color=CL, stroke_width=6) for y in ys])
        lm = VGroup(*[eq(s, 34).next_to([x0+0.95, y, 0], RIGHT, buff=0.2) for y, s in zip(ys, ["m-2", "m-1", "m", "m+1", "m+2"])])
        self.say("7a", 1.8, Write(a), Write(b))
        c = eq(r"\hLz(\hLpm\psi) = (\hLpm\hLz \pm \hbar\hLpm)\psi = \hbar(m\pm1)\,\hLpm\psi", 34).move_to([X-0.1, -1.2, 0])
        ball = Dot([x0-0.3, ys[2], 0], 0.15, color=CY)
        up = lambda i, s: CurvedArrow([x0-1.0, ys[i], 0], [x0-1.0, ys[i+s], 0], angle=-s*PI*0.7, color=CP if s > 0 else CR, stroke_width=4, tip_length=0.2)
        u, dn = up(2, 1), up(2, -1)
        ul = eq(r"\hLp", 36).next_to(u, LEFT, buff=0.1); dl = eq(r"\hLm", 36).next_to(dn, LEFT, buff=0.1)
        self.say("7b", [FadeIn(rung), FadeIn(lm), FadeIn(ball)], Write(c, run_time=1.8), [Create(u), FadeIn(ul), Later(lambda: ball.animate.shift(UP*(ys[1]-ys[0])))],
                 0.4, Later(lambda: ball.animate.shift(DOWN*(ys[1]-ys[0]))), [Create(dn), FadeIn(dl), Later(lambda: ball.animate.shift(DOWN*(ys[1]-ys[0])))])
        self.play(FadeOut(a), FadeOut(b), FadeOut(c), run_time=0.4)
        n = stack(eq(r"\hLmp\hLpm = \hLsq - \hLz^2 \mp \hbar\hLz", 38),
                  eq(r"\|\hLpm\psi\|^2 = \hbar^2\left[\lambda - m(m\pm1)\right] \geq 0", 42), buff=0.4, at=[X, 1.8, 0])
        self.say("7c", Write(n[0]), Write(n[1]), Create(box(n[1])))
        lm2 = VGroup(*[eq(s, 34).next_to([x0+0.95, y, 0], RIGHT, buff=0.2) for y, s in zip(ys, [r"-\ell", r"-\ell+1", r"\vdots", r"\ell-1", r"\ell"])])
        t = eq(r"m=\ell:\quad \hLp\psi = 0 \;\Rightarrow\; \lambda = \ell(\ell+1)", 42).move_to([X, 0.1, 0])
        cap = VGroup(Line([x0-1.2, ys[4]+0.4, 0], [x0+1.2, ys[4]+0.4, 0], color=CF, stroke_width=6))
        bot = VGroup(Line([x0-1.2, ys[0]-0.4, 0], [x0+1.2, ys[0]-0.4, 0], color=CF, stroke_width=6))
        self.say("7d", 0.6, [FadeOut(lm), FadeOut(u), FadeOut(dn), FadeOut(ul), FadeOut(dl), FadeIn(VGroup(*lm2[2:]))],
                 [ball.animate(run_time=1.2).move_to([x0, ys[4], 0]), FadeIn(cap)], 4.5, Write(t, run_time=2), Create(box(t, CL)))
        s = stack(eq(r"\textstyle m=-\ell:\quad \hLm\psi = 0", 42), VGroup(eq(r"m = -\ell,\,-\ell+1,\,\dots,\,\ell", 38), jp("（2ℓ + 1 個）", 26)).arrange(RIGHT, buff=0.1), buff=0.35, at=[X, -1.5, 0])
        self.say("7e", [ball.animate(run_time=1.4).move_to([x0, ys[0], 0]), FadeIn(bot), FadeIn(VGroup(*lm2[:2]))], Write(s[0]), 1.6, Write(s[1]))
        self.wipe()
        f = stack(eq(r"\hLsq\ :\ \hbar^2\,\ell(\ell+1),\qquad \ell = 0,\,1,\,2,\,\dots", 50), eq(r"\hLz\ :\ \hbar m,\qquad m = -\ell,\,\dots,\,\ell", 50), buff=0.5, at=[0, 1.3, 0])
        tb = stack(VGroup(jp("代数だけ：", 28, MUTE), eq(r"\ell = 0,\ \tfrac12,\ 1,\ \tfrac32,\ 2,\ \dots", 38)).arrange(RIGHT, buff=0.3),
                   VGroup(jp("軌道角運動量：", 28, CL), eq(r"m\in\mathbb Z\;\Rightarrow\; \ell = 0,\ 1,\ 2,\ \dots", 38)).arrange(RIGHT, buff=0.3), buff=0.35, at=[0, -1.4, 0])
        self.say("7f", FadeIn(tb[0]), 2.4, FadeIn(tb[1]), 0.8, Write(f, run_time=2), Create(box(f, CL)))
        self.wipe(self.sub)


# --- 球面上の関数を画素ごとに描く (平行投影、仰角 el) ---
N, EL = 150, 22*DEGREES
_g = np.linspace(-1.02, 1.02, N); U, W = np.meshgrid(_g, -_g)
RHO = U**2 + W**2; INS = RHO <= 1; DD = np.sqrt(np.clip(1-RHO, 0, 1))
Xs, Ys_, Zs = DD*np.cos(EL) - W*np.sin(EL), U, DD*np.sin(EL) + W*np.cos(EL)
TH, PHI = np.arccos(np.clip(Zs, -1, 1)), np.arctan2(Ys_, Xs)
SHADE = 0.55 + 0.45*DD
ALPHA = (np.clip((1.0-np.sqrt(RHO))*N/2/1.02, 0, 1)*255).astype(np.uint8)
HEX = lambda h: np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], float)
POS, NEG, MID = HEX("#F0647C"), HEX("#4C9BE8"), HEX("#E4E8EE")


def ball_rgba(val):
    v = np.clip(val, -1, 1)[..., None]
    c = np.where(v > 0, MID+(POS-MID)*np.abs(v), MID+(NEG-MID)*np.abs(v))*SHADE[..., None]
    return np.dstack([c.astype(np.uint8), ALPHA])


YLM = {(l, m): (lambda y: y/np.abs(y).max())(sph_harm_y(l, m, TH, PHI)) for l in range(4) for m in range(-l, l+1)}
CW, CH = int(N*1.28), int(N*1.1)


def pyramid(tau):
    im = np.zeros((CH*4, CW*7, 4), np.uint8)
    for (l, m), y in YLM.items():
        r0, c0 = l*CH+(CH-N)//2, (m+3)*CW+(CW-N)//2
        im[r0:r0+N, c0:c0+N] = ball_rgba((y*np.exp(-1j*tau)).real)
    return im


class S08(Base):
    def construct(self):
        self.header("7. 固有関数 ― 球面調和関数")
        a = stack(eq(r"\hLsq = -\hbar^2\left[\frac{1}{\sin\theta}\frac{\partial}{\partial\theta}\left(\sin\theta\frac{\partial}{\partial\theta}\right)+\frac{1}{\sin^2\theta}\frac{\partial^2}{\partial\varphi^2}\right]", 40),
                  eq(r"\hLsq\,Y_{\ell m} = \hbar^2 \ell(\ell+1)\,Y_{\ell m},\qquad \hLz\,Y_{\ell m} = \hbar m\,Y_{\ell m}", 46), buff=0.5, at=[0, 1.3, 0], left=False)
        self.say("8a", FadeIn(a[0]), Write(a[1], run_time=1.6), Create(box(a[1], CL)))
        self.play(a[0].animate.set_opacity(0.35), run_time=0.3)
        b = stack(eq(r"\hLp Y_{\ell\ell} = \hbar e^{i\varphi}\left(\frac{\partial}{\partial\theta}+i\cot\theta\,\frac{\partial}{\partial\varphi}\right)Y_{\ell\ell} = 0 \;\Rightarrow\; Y_{\ell\ell}\propto \sin^\ell\theta\; e^{i\ell\varphi}", 38),
                  eq(r"Y_{\ell,m-1} \propto \hLm\,Y_{\ell m}", 40), buff=0.4, at=[0, -1.5, 0], left=False)
        self.say("8b", 0.6, Write(b[0], run_time=2.4), 5.0, Write(b[1]))
        self.wipe()
        tau = ValueTracker(0); H = 5.1
        im = ImageMobject(pyramid(0)); im.height = H; im.move_to([0.2, 0.15, 0])
        w, h = im.width/7, H/4
        ll = VGroup(*[eq(rf"\ell={l}", 34).move_to([0.2-w*(l+0.5)-0.55, 0.15+H/2-h*(l+0.5), 0]) for l in range(4)])
        ml = VGroup(*[eq(f"m={m}" if m <= 0 else f"m=+{m}", 28).set_color(MUTE).move_to([0.2+m*w, 0.15-H/2-0.1, 0]) for m in range(-3, 4)])
        lg = VGroup(VGroup(Dot(color="#F0647C", radius=0.12), jp("正", 24)).arrange(RIGHT, buff=0.15), VGroup(Dot(color="#4C9BE8", radius=0.12), jp("負", 24)).arrange(RIGHT, buff=0.15),
                    eq(r"\mathrm{Re}\,Y_{\ell m}", 34)).arrange(RIGHT, buff=0.35).move_to([4.4, 2.6, 0])
        nn = jp("各球とも最大値で規格化", 20, MUTE).next_to(lg, DOWN, buff=0.2, aligned_edge=LEFT)
        self.say("8c", [FadeIn(im, run_time=1.2), FadeIn(ll), FadeIn(ml), FadeIn(lg), FadeIn(nn)])
        def upd(mob):
            mob.pixel_array = pyramid(tau.get_value())
        im.add_updater(upd)
        ph = eq(r"\mathrm{Re}\,(Y_{\ell m}\,e^{-i\tau})", 34).move_to(lg[2], aligned_edge=LEFT)
        self.say("8d", 2.6, [FadeOut(lg[2]), FadeIn(ph), tau.animate(run_time=6.6, rate_func=linear).set_value(TAU*1.5)])
        im.clear_updaters()
        self.wipe(self.sub)


class S09(Base):
    def construct(self):
        self.header("8. 大きさと成分の意味")
        cam = Cam(-90, 14, 1.0, [-3.7, -0.05, 0]); R = np.sqrt(6)
        zax = VGroup(Arrow(cam([0, 0, -2.75]), cam([0, 0, 2.95]), color=MUTE, buff=0, stroke_width=3, tip_length=0.2), eq("L_z", 34).move_to(cam([0.55, 0, 2.95])))
        sph = Circle(R, color=MUTE, stroke_width=1.5).move_to(cam([0, 0, 0]))
        cols = {2: CP, 1: CY, 0: CL, -1: CR, -2: "#B79CF0"}; cones = VGroup()
        for m, col in cols.items():
            q = np.sqrt(6-m*m); g = VGroup(cam.curve(lambda t: np.array([q*np.cos(t), q*np.sin(t), m]), 0, TAU, stroke_color=col, stroke_width=3))
            g.add(vec(cam([0, 0, 0]), cam([q, 0, m]), col, 5)); cones.add(g)
        labs = VGroup(*[eq(s, 32).set_color(cols[m]).move_to(cam([-np.sqrt(6-m*m)-(0.42 if m >= 0 else 0.55), 0, m])) for m, s in zip(cols, [r"2\hbar", r"\hbar", "0", r"-\hbar", r"-2\hbar"])])
        X = 3.2
        a = stack(eq(r"\ell=2:", 42), eq(r"|\LL| = \sqrt{2\cdot 3}\,\hbar \approx 2.45\,\hbar", 46), eq(r"\max \Lz = 2\hbar", 46), buff=0.35, at=[X, 1.5, 0])
        self.add(sph, zax)
        self.say("9a", [FadeIn(a[0]), LaggedStart(*[FadeIn(c) for c in cones], lag_ratio=0.2, run_time=2.2), FadeIn(labs)], 1.4, Write(a[1]), 4.2, Write(a[2]))
        b = eq(r"\sqrt{\ell(\ell+1)} > \ell \qquad (\ell\geq 1)", 46).move_to([X, -0.6, 0])
        self.say("9b", Write(b), 0.5, Create(box(b)))
        self.play(FadeOut(a), *[FadeOut(m) for m in self.mobjects if isinstance(m, SurroundingRectangle)], b.animate.move_to([X, 2.0, 0]), run_time=0.5)
        c = stack(eq((r"\langle \hLx^2+\hLy^2\rangle", r"= \hbar^2\left[\ell(\ell+1)-m^2\right]"), 40), eq(r"\geq \hbar^2 \ell", 40), buff=0.3, at=[X, 0.4, 0])
        cont(c[0], c[1])
        self.say("9c", 4.8, Write(c[0], run_time=1.4), 1.0, Write(c[1]), Create(box(c)))
        w = stack(jp("円錐の図は比喩", 30, CF, "BOLD"), VGroup(eq(r"\LL^2,\ \Lz", 34), jp("は確定、　", 25), eq(r"\Lx,\ \Ly", 34), jp("は不確定", 25)).arrange(RIGHT, buff=0.2), buff=0.35, at=[X, -1.7, 0], left=False)
        self.say("9d", FadeIn(w[0]), 2.6, [*[cn[1].animate.set_opacity(0.0) for cn in cones], *[cn[0].animate.set_stroke(width=9, opacity=0.45) for cn in cones]], FadeIn(w[1]))
        self.wipe(self.sub)


class S10(Base):
    def construct(self):
        self.header("9. 古典論との対応")
        O = np.array([-4.2, 0.1, 0]); g = ValueTracker(0)
        q = lambda: O+1.7*np.array([np.cos(g.get_value()), np.sin(g.get_value()), 0])
        tv = lambda: np.array([-np.sin(g.get_value()), np.cos(g.get_value()), 0])
        fig = always_redraw(lambda: VGroup(Circle(1.7, color=MUTE, stroke_width=2).move_to(O), vec(O, q(), CR), vec(q(), q()+1.0*tv(), CP), Dot(q(), 0.16, color=FG)))
        a = stack(eq(r"m_0=1\,\mathrm{kg},\quad r=1\,\mathrm{m},\quad v=1\,\mathrm{m/s}", 38), eq(r"|\LL| = m_0vr = 1\,\mathrm{J\,s}", 48), buff=0.4, at=[2.8, 1.8, 0])
        self.add(fig)
        self.say("10a", 3.4, [to(g, 4.5, 5.5), FadeIn(a[0])], [to(g, 7, 3.0), Write(a[1])])
        b = stack(eq(r"\ell \approx \frac{|\LL|}{\hbar} = \frac{1\,\mathrm{J\,s}}{1.05\times10^{-34}\,\mathrm{J\,s}} \approx 10^{34}", 40),
                  eq(r"\frac{\Delta L}{L}\sim\frac1\ell\sim 10^{-34},\qquad \frac{|\LL|}{\max\Lz}=\sqrt{1+\tfrac1\ell}\to 1", 36), buff=0.45, at=[2.6, -1.0, 0])
        self.say("10b", [to(g, 11.4, 5.4), Write(b[0], run_time=2)], [to(g, 15.8, 5.4), Write(b[1], run_time=2)])
        self.wipe()
        l = ValueTracker(1); C = np.array([-3.9, 0.1, 0]); th = np.linspace(0, TAU, 400)
        def lobe():
            rr = 2.2*np.abs(np.sin(th))**(2*l.get_value())
            return VMobject(stroke_color=CL, stroke_width=4, fill_color=CL, fill_opacity=0.35).set_points_as_corners([C+rr[i]*np.array([np.sin(th[i]), np.cos(th[i]), 0]) for i in range(400)])
        fr = VGroup(Circle(2.2, color=MUTE, stroke_width=1.2).move_to(C), Arrow(C+DOWN*2.5, C+UP*2.7, color=MUTE, buff=0, stroke_width=2, tip_length=0.18), eq("z", 32).move_to(C+np.array([0.3, 2.6, 0])))
        def sim():
            v = np.sin(TH)**(2*l.get_value()); c = (HEX("#1B2538")+(HEX(CL)-HEX("#1B2538"))*v[..., None])*(0.75+0.25*DD[..., None])
            return np.dstack([c.astype(np.uint8), ALPHA])
        sp = ImageMobject(sim()); sp.height = 4.2; sp.move_to([1.2, 0.1, 0]); sp.add_updater(lambda k: setattr(k, "pixel_array", sim()))
        lab = always_redraw(lambda: VGroup(eq(r"\ell =", 48), Integer(int(round(l.get_value())), font_size=48, color=CY)).arrange(RIGHT, buff=0.2).move_to([5.2, 0.9, 0]))
        f = VGroup(eq(r"|Y_{\ell\ell}|^2\propto\sin^{2\ell}\theta", 38), jp("最大値で規格化", 22, MUTE)).arrange(DOWN, buff=0.25).move_to([5.2, -0.5, 0])
        self.add(fr, always_redraw(lobe), sp, lab, f)
        self.say("10c", 1.2, l.animate(run_time=6.0, rate_func=lambda t: t*t).set_value(60))
        sp.clear_updaters(); self.wipe()
        e = VGroup(VGroup(jp("古典論", 30, CP, "BOLD"), eq(r"\frac{d\LL}{dt} = \R\times\F", 54)).arrange(RIGHT, buff=0.9),
                   VGroup(jp("量子論", 30, CL, "BOLD"), eq(r"\frac{d}{dt}\langle\hL\rangle = \langle\hR\times\F(\hR)\rangle", 54)).arrange(RIGHT, buff=0.9)).arrange(DOWN, buff=0.8, aligned_edge=LEFT).move_to([0, 0.6, 0])
        nt = eq(r"\F(\R) = -\nabla V(\R)", 34).set_color(MUTE).move_to([0, -1.9, 0])
        n2 = VGroup(jp("ただし一般に", 24, MUTE), eq(r"\langle\hR\times\F(\hR)\rangle \neq \langle\hR\rangle\times\F(\langle\hR\rangle)", 34)).arrange(RIGHT, buff=0.25)
        VGroup(nt, n2).arrange(RIGHT, buff=0.9).move_to([0, -1.9, 0])
        self.say("10d", FadeIn(e[0]), 0.8, Write(e[1]), [FadeIn(nt), FadeIn(n2)])
        self.wipe(self.sub)


class S11(Base):
    def construct(self):
        self.header("まとめ")
        rows = [("定義", r"\LL=\R\times\Pp", r"\hL=-i\hbar\,\R\times\nabla"),
                ("回転の生成", r"\delta\R=\delta\varphi\{\R,\,\n\cdot\LL\}", r"\psi\to e^{-i\alpha\,\n\cdot\hL/\hbar}\psi"),
                ("代数", r"\{\Lx,\Ly\}=\Lz", r"[\hLx,\hLy]=i\hbar\hLz"),
                ("保存則（回転対称な系）", r"\{\LL,H\}=0", r"[\hL,\hat H]=0"),
                ("とりうる値", None, r"\hbar^2 \ell(\ell+1),\ \ \hbar m")]
        ys = [1.55, 0.75, -0.05, -0.85, -1.75]; xs = [-5.2, -1.5, 3.7]
        hd = VGroup(jp("古典論", 30, CP, "BOLD").move_to([xs[1], 2.4, 0]), jp("量子論", 30, CL, "BOLD").move_to([xs[2], 2.4, 0]),
                    Line([-6.6, 2.05, 0], [6.6, 2.05, 0], color=MUTE, stroke_width=2))
        T = VGroup(*[VGroup(jp(n, 26 if len(n) < 8 else 21, MUTE).move_to([xs[0], y, 0]), (eq(c, 38) if c else jp("連続", 30)).move_to([xs[1], y, 0]), eq(q, 38).move_to([xs[2], y, 0]))
                     for (n, c, q), y in zip(rows, ys)])
        ln = Line([-6.6, -1.3, 0], [6.6, -1.3, 0], color=MUTE, stroke_width=1)
        self.say("11a", FadeIn(hd), LaggedStart(*[FadeIn(t) for t in T[:4]], lag_ratio=0.6, run_time=6))
        self.say("11b", 0.8, [Indicate(T[2][2], color=None, scale_factor=1.15)], 1.6, [Indicate(T[0][2], color=None, scale_factor=1.15)])
        self.say("11c", [Create(ln), FadeIn(T[4])], Create(box(T[4][2], CL)), gap=1.4)
        self.remove(self.sub); self.sub = None; self.head_old = self.head; self.play(FadeOut(self.head), run_time=0.3)
        self.wipe()
        c = stack(jp("この動画で扱わなかったこと：スピン、角運動量の合成、磁場との相互作用", 25, MUTE),
                  jp("音声　VOICEVOX:玄野武宏", 25), jp("映像　Manim Community", 25), buff=0.4, at=[0, 0, 0], left=False)
        self.play(FadeIn(c), run_time=0.6); self.wait(3.2); self.play(FadeOut(c), run_time=0.6)
