"""前半: 導入・古典論・生成子・量子化。"""
from common import *


class S00(Base):
    def construct(self):
        t = jp("角運動量", 76, FG, "BOLD")
        s = jp("古典論の定義から、量子論の軌道角運動量へ", 34, CL)
        VGroup(t, s).arrange(DOWN, buff=0.4)
        self.play(FadeIn(t, shift=UP*0.2), run_time=0.9); self.play(FadeIn(s), run_time=0.7); self.wait(1.0)
        self.play(FadeOut(t), FadeOut(s), run_time=0.5)

        cam = Cam(-60, 24, 1.75, [-3.7, -0.7, 0]); ang = ValueTracker(0.3)
        P = lambda a: np.array([np.cos(a), np.sin(a), 0])
        T = lambda a: np.array([-np.sin(a), np.cos(a), 0])
        orbit = cam.curve(P, 0, TAU, stroke_color=MUTE, stroke_width=2)
        O = Dot(cam([0, 0, 0]), 0.05, color=FG)
        lv = vec(cam([0, 0, 0]), cam([0, 0, 1.6]), CL, 8); ll = eq(r"\LL", 46).next_to(lv, UP, buff=0.1)
        rv = always_redraw(lambda: vec(cam([0, 0, 0]), cam(P(ang.get_value())), CR))
        pv = always_redraw(lambda: vec(cam(P(ang.get_value())), cam(P(ang.get_value()) + 0.75*T(ang.get_value())), CP))
        dot = always_redraw(lambda: Dot(cam(P(ang.get_value())), 0.1, color=FG))
        self.add(orbit, O, rv, pv, dot, lv, ll)

        def gauge(x, name, color):
            line = Line([x, -2.2, 0], [x, 2.0, 0], color=MUTE, stroke_width=4)
            return VGroup(line, jp(name, 28, color).next_to(line, UP, buff=0.22), eq("L_z", 34).next_to(line, DOWN, buff=0.12))
        gc = gauge(1.7, "古典論：連続", CP)
        val = ValueTracker(0.0)
        cd = always_redraw(lambda: Dot([1.7, val.get_value(), 0], 0.13, color=CP))
        self.play(FadeIn(gc), run_time=0.4); self.add(cd)
        self.say("0a", [ang.animate(run_time=6.6, rate_func=linear).set_value(0.3+TAU*1.5),
                        val.animate(run_time=6.6, rate_func=lambda t: 0.5*np.sin(3*PI*t)*1.0).set_value(3.2)], gap=0.2)
        gq = gauge(5.0, "量子論：離散", CL)
        ys = [-1.8, -0.9, 0.0, 0.9, 1.8]
        ticks = VGroup(*[VGroup(Line([4.7, y, 0], [5.3, y, 0], color=CL, stroke_width=5),
                                eq(s, 32).next_to([5.35, y, 0], RIGHT, buff=0.12))
                         for y, s in zip(ys, [r"-2\hbar", r"-\hbar", "0", r"\hbar", r"2\hbar"])])
        idx = ValueTracker(0)
        seq = [2, 3, 1, 4, 2, 0, 3, 2]
        qd = always_redraw(lambda: Dot([5.0, ys[seq[min(7, int(idx.get_value()))]], 0], 0.14, color=CY))
        self.play(FadeIn(gq), FadeIn(ticks), run_time=0.5); self.add(qd)
        self.say("0b", [ang.animate(run_time=7.3, rate_func=linear).set_value(0.3+TAU*3),
                        idx.animate(run_time=7.3, rate_func=linear).set_value(7.6)])
        self.wipe(t=0.4)
        names = ["古典力学での定義", "回転の生成子", "正準量子化", "交換関係", "固有値と固有関数", "古典論との対応"]
        cards = VGroup()
        for i, nme in enumerate(names):
            c = RoundedRectangle(width=3.9, height=1.25, corner_radius=0.15, stroke_color=CP if i < 2 else CL,
                                 stroke_width=2.5, fill_color="#182134", fill_opacity=1)
            cards.add(VGroup(c, jp(f"{i+1}", 24, MUTE).move_to(c.get_left()+RIGHT*0.3), jp(nme, 27).move_to(c.get_center()+RIGHT*0.12)))
        cards.arrange_in_grid(2, 3, buff=(0.45, 0.6)).move_to([0, -0.5, 0])
        top = eq(r"\LL = \R \times \Pp", 64).move_to([0, 2.2, 0])
        self.say("0c", FadeIn(top, run_time=0.8), 1.6,
                 LaggedStart(*[FadeIn(c, shift=RIGHT*0.2) for c in cards], lag_ratio=0.4, run_time=4))
        self.wipe(self.sub); self.remove(self.sub)


class S01(Base):
    def construct(self):
        self.header("1. 古典力学での定義")
        O = np.array([-5.6, -1.7, 0]); P = O + np.array([2.9, 1.1, 0]); pv = np.array([0.7, 2.0, 0])
        do, dp = Dot(O, 0.07, color=FG), Dot(P, 0.11, color=FG)
        r = vec(O, P, CR); p = vec(P, P+pv, CP)
        lo = eq("O", 36).next_to(do, DOWN, buff=0.12)
        lr = eq(r"\R", 44).next_to(r.get_center(), DOWN, buff=0.22); lp = eq(r"\Pp", 44).next_to(p.get_end(), RIGHT, buff=0.12)
        self.say("1a", [FadeIn(do), FadeIn(lo), FadeIn(dp)], [GrowArrow(r), FadeIn(lr)], [GrowArrow(p), FadeIn(lp)])
        X = 3.3
        e1 = eq(r"\LL = \R \times \Pp", 62).move_to([X, 2.0, 0])
        e2 = eq(r"\Pp = m\,\frac{d\R}{dt}", 38).next_to(e1, DOWN, buff=0.4)
        self.say("1b", Write(e1, run_time=1.4), 0.8, FadeIn(e2), Create(box(e1)))
        para = Polygon(O, P, P+pv, O+pv, stroke_color=CL, stroke_width=2, fill_color=CL, fill_opacity=0.22)
        u = (P-O)/np.linalg.norm(P-O)
        ext = DashedLine(P, P+1.5*u, color=MUTE)
        th = Angle(Line(P, P+u), Line(P, P+pv), radius=0.5, color=CY)
        lth = eq(r"\theta", 36).move_to(P + 0.8*rotate_vector(u, 0.42))
        e3 = eq((r"|\LL|", r"= r\,p\,\sin\theta"), 46).move_to([X, -0.3, 0])
        self.bring_to_back(para)
        self.say("1c", [Create(ext), Create(th), FadeIn(lth)], Write(e3), FadeIn(para))
        par = np.dot(pv, u)*u; per = pv - par
        v1 = vec(P, P+par, MUTE, 4); v2 = vec(P, P+per, CY, 6)
        d1 = DashedLine(P+pv, P+per, color=MUTE); d2 = DashedLine(P+pv, P+par, color=MUTE)
        l2 = eq(r"\textcolor{cy}{p_\perp}", 40).next_to(P+per, UL, buff=0.08)
        e4 = eq(r"= r\,\textcolor{cy}{p_\perp}", 46).next_to(e3, DOWN, buff=0.35)
        cont(e3, e4)
        self.say("1d", [para.animate.set_opacity(0.1), FadeOut(th), FadeOut(lth), FadeOut(ext)],
                 [Create(d1), Create(d2), GrowArrow(v1), GrowArrow(v2), FadeIn(l2)], Write(e4))
        self.wipe()
        # 3次元での向き
        az = ValueTracker(-70)
        a, b = np.array([1.5, 0.2, 0]), np.array([0.3, 1.3, 0]); L = np.cross(a, b)
        def pic():
            c = Cam(az.get_value(), 25, 1.45, [-3.8, -1.1, 0]); o = np.zeros(3)
            plane = Polygon(*[c(q) for q in ([-1.6, -1.6, 0], [2.1, -1.6, 0], [2.1, 2.1, 0], [-1.6, 2.1, 0])],
                            stroke_width=1, stroke_color=MUTE, fill_color="#24304A", fill_opacity=0.6)
            return VGroup(plane, Polygon(c(o), c(a), c(a+b), c(b), stroke_width=0, fill_color=CL, fill_opacity=0.3),
                          vec(c(o), c(a), CR), vec(c(o), c(b), CP), vec(c(o), c(L), CL, 8),
                          eq(r"\R", 40).move_to(c(a*1.15)), eq(r"\Pp", 40).move_to(c(b*1.18)),
                          eq(r"\LL", 46).move_to(c(L)+UP*0.3))
        pc = always_redraw(pic)
        comp = stack(eq(r"\Lx = y\,p_z - z\,p_y", 46), eq(r"\Ly = z\,p_x - x\,p_z", 46), eq(r"\Lz = x\,p_y - y\,p_x", 46),
                     buff=0.45, at=[3.2, 0.3, 0])
        self.add(pc)
        self.say("1e", to(az, -40, 3.2, smooth),
                 [to(az, -20, 2.6, smooth), LaggedStart(*[Write(c) for c in comp], lag_ratio=0.35, run_time=2.6)])
        self.wipe()
        O = np.array([-5.7, -1.9, 0]); O2 = O + np.array([1.9, -0.1, 0]); P = O + np.array([3.2, 2.3, 0])
        fig = VGroup(Dot(O, 0.07), Dot(O2, 0.07), Dot(P, 0.11), vec(O, P, CR), vec(P, P+np.array([-0.5, 1.5, 0]), CP),
                     eq("O", 34).next_to(O, DOWN, buff=0.12), eq("O'", 34).next_to(O2, DOWN, buff=0.12),
                     eq(r"\R", 40).move_to((O+P)/2+UL*0.3), eq(r"\Pp", 40).move_to(P+np.array([-0.1, 1.4, 0])))
        va = vec(O, O2, CY); vr2 = vec(O2, P, "#9CCBF2")
        la = eq(r"\A", 40).next_to(va, DOWN, buff=0.12); lr2 = eq(r"\R'", 40).move_to((O2+P)/2+RIGHT*0.42)
        es = stack(eq(r"\R' = \R - \A", 44), eq((r"\LL'", r"= \R'\times\Pp"), 44), eq(r"= \LL - \A\times\Pp", 44), buff=0.45, at=[3.0, 0.2, 0])
        cont(es[1], es[2])
        self.say("1f", FadeIn(fig), 2.8, [GrowArrow(va), FadeIn(la)], [GrowArrow(vr2), FadeIn(lr2), Write(es[0])], Write(es[1]), Write(es[2]))
        self.wipe(self.sub)


def kepler(M, e=0.6):
    E = M
    for _ in range(50):
        E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E


class S02(Base):
    def construct(self):
        self.header("1. 古典力学 ― 時間変化と保存則")
        a = eq(r"\frac{d\LL}{dt} = \frac{d}{dt}\left(\R\times\Pp\right)", 48).move_to([-3.4, 1.7, 0])
        t1 = eq(r"\dot{\R}\times\Pp", 48); pl = eq("+", 48); t2 = eq(r"\R\times\dot{\Pp}", 48); e0 = eq("=", 48)
        g = VGroup(e0, t1, pl, t2).arrange(RIGHT, buff=0.3).next_to(a, RIGHT, buff=0.35)
        br = Brace(t1, DOWN, color=MUTE); bt = eq(r"\dot{\R}\times m\dot{\R} = \bm 0", 36).next_to(br, DOWN, buff=0.12)
        VGroup(a, g, br, bt).set_x(0)
        self.say("2a", Write(a, run_time=1.3), 0.4, Write(g, run_time=1.3), [GrowFromCenter(br), FadeIn(bt)],
                 Create(Line(t1.get_corner(DL)+DL*0.08, t1.get_corner(UR)+UR*0.08, color=CF, stroke_width=5), run_time=0.8))
        b = eq(r"\frac{d\LL}{dt} = \R\times\F = \bm N", 58).move_to([0, -1.1, 0])
        nt = jp("（ニュートンの運動方程式 dp/dt = F を用いた）", 22, MUTE).next_to(b, DOWN, buff=0.4)
        self.say("2b", Write(b, run_time=1.5), [Create(box(b)), FadeIn(nt)])
        self.wipe()
        O = np.array([-4.2, -0.2, 0]); ang = ValueTracker(0.4)
        Q = lambda: O + 1.9*np.array([np.cos(ang.get_value()), np.sin(ang.get_value()), 0])
        fig = always_redraw(lambda: VGroup(Circle(1.9, color=MUTE, stroke_width=1.5).move_to(O), vec(O, Q(), CR),
                                           vec(Q()+0.0*O, Q()+(O-Q())*0.5, CF, 9), Dot(Q(), 0.11, color=FG), Dot(O, 0.08, color=CY),
                                           eq(r"\F", 40).move_to(O+(Q()-O)*0.75+0.35*rotate_vector((Q()-O)/1.9, PI/2))))
        es = stack(eq(r"\F = f(r)\,\frac{\R}{r}", 46), eq(r"\R\times\F = \bm 0", 46), eq(r"\LL = \text{const.}", 54), buff=0.5, at=[2.8, 0.1, 0])
        self.add(fig)
        self.say("2c", [to(ang, 1.4, 2.8), Write(es[0], run_time=1.4)],
                 [to(ang, 2.2, 2.4), Write(es[1], run_time=1.2)],
                 [to(ang, 2.75, 1.6), Write(es[2], run_time=1.2)], Create(box(es[2]), run_time=0.8))
        self.wipe()
        # ケプラー運動: ケプラー方程式を解いた実際の時間発展
        A, e = 2.9, 0.6; B = A*np.sqrt(1-e*e); S = np.array([-2.9+A*e, 0.1, 0])
        pos = lambda M: S + np.array([A*(np.cos(kepler(M, e))-e), B*np.sin(kepler(M, e)), 0])
        ell = VMobject(stroke_color=MUTE, stroke_width=2).set_points_as_corners([pos(m) for m in np.linspace(0, TAU, 160)])
        T = ValueTracker(-0.35); w = 0.7
        def sector(m0, m1, col):
            return Polygon(S, *[pos(m) for m in np.linspace(m0, m1, 24)], stroke_width=0, fill_color=col, fill_opacity=0.5)
        def sectors():
            t = T.get_value(); g = VGroup()
            for c, col in ((0, CP), (PI, CL)):
                s0 = c - w/2
                if t > s0 + 0.02:
                    g.add(sector(s0, min(t, s0+w), col))
            return g
        self.add(ell, Dot(S, 0.17, color=CY), always_redraw(sectors),
                 always_redraw(lambda: Line(S, pos(T.get_value()), color=CR, stroke_width=4)),
                 always_redraw(lambda: Dot(pos(T.get_value()), 0.11, color=FG)))
        k = stack(eq(r"\frac{dS}{dt} = \frac{|\LL|}{2m} = \text{const.}", 46), jp("塗った2つの扇形は、同じ時間に\n掃いた領域で、面積が等しい", 25, MUTE),
                  buff=0.5, at=[4.2, 0.1, 0])
        self.say("2d", [T.animate(run_time=8.6, rate_func=linear).set_value(-0.35+TAU), Succession(Wait(1.2), FadeIn(k[0]), Wait(3), FadeIn(k[1]))])
        self.wipe()
        x = jp("角運動量の保存", 40, CL); y = jp("回転対称性", 40, CY); ar = DoubleArrow(LEFT, RIGHT, color=FG)
        VGroup(x, ar, y).arrange(RIGHT, buff=0.5).move_to([0, 0.2, 0])
        self.say("2e", FadeIn(x), 2.6, [GrowFromCenter(ar), FadeIn(y)])
        self.wipe(self.sub)


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis], float)


def brick(cam, M):
    h = np.array([0.95, 0.6, 0.28])
    faces = VGroup(); fs = []
    for ax, cols in enumerate([(CF, "#8C3B49"), (CL, "#437A53"), (CR, "#355F85")]):
        for sg, col in zip((1, -1), cols):
            u, v = [(1, 2), (2, 0), (0, 1)][ax]; pts = []
            for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                q = np.zeros(3); q[ax] = sg*h[ax]; q[u] = su*h[u]; q[v] = sv*h[v]; pts.append(M @ q)
            nrm = np.zeros(3); nrm[ax] = sg
            if cam.depth(M @ nrm) > 0:
                fs.append(Polygon(*[cam(p) for p in pts], stroke_color=BG, stroke_width=2, fill_color=col, fill_opacity=1))
    return faces.add(*fs)


class S03(Base):
    def construct(self):
        self.header("2. 角運動量は「回転の生成子」")
        cam = Cam(-70, 22, 2.0, [-4.2, -1.9, 0]); d = ValueTracker(0.0)
        v = lambda a: np.array([1.05*np.cos(a), 1.05*np.sin(a), 1.35]); a0 = -2.35
        st = VGroup(vec(cam([0, 0, 0]), cam([0, 0, 2.15]), CY), eq(r"\n", 42).next_to(cam([0, 0, 2.15]), RIGHT, buff=0.12),
                    cam.curve(v, 0, TAU, stroke_color=MUTE, stroke_width=2), vec(cam([0, 0, 0]), cam(v(a0)), CR),
                    eq(r"\R", 42).move_to(cam(v(a0)*0.5)+LEFT*0.4))
        mv = always_redraw(lambda: VGroup(vec(cam([0, 0, 0]), cam(v(a0+d.get_value())), "#9CCBF2", 5),
                                          vec(cam(v(a0)), cam(v(a0+d.get_value())), CF, 6)) if d.get_value() > 0.03 else VGroup())
        ld = eq(r"\textcolor{cf}{\delta\bm r}", 42).move_to(cam(v(a0+0.35))+UP*0.42+RIGHT*0.05)
        e1 = stack(eq(r"\delta\R = \delta\varphi\;\n\times\R", 48), eq(r"\delta\Pp = \delta\varphi\;\n\times\Pp", 48), buff=0.4, at=[2.6, 1.5, 0])
        self.add(mv)
        self.say("3a", FadeIn(st), 2.0, d.animate(run_time=2).set_value(0.7), [FadeIn(ld), Write(e1[0])], 1.6, Write(e1[1]))
        self.play(FadeOut(st), FadeOut(mv), FadeOut(ld), e1.animate.move_to([-3.6, 1.8, 0]), run_time=0.7)
        self.remove(mv)
        pb = eq(r"\{A,B\} = \sum_i\left(\frac{\partial A}{\partial r_i}\frac{\partial B}{\partial p_i}-\frac{\partial A}{\partial p_i}\frac{\partial B}{\partial r_i}\right)", 36).move_to([3.1, 1.8, 0])
        e2 = stack(eq(r"\delta\R = \delta\varphi\,\{\R,\ \n\cdot\LL\}", 50), eq(r"\delta\Pp = \delta\varphi\,\{\Pp,\ \n\cdot\LL\}", 50), buff=0.35, at=[0, -0.4, 0])
        self.say("3b", FadeIn(pb), 0.8, Write(e2[0]), Write(e2[1]))
        bx = box(e2, CL); cap = jp("角運動量 ＝ 回転の生成子", 36, CL, "BOLD").next_to(bx, DOWN, buff=0.3)
        self.say("3c", Create(bx), FadeIn(cap))
        self.wipe()
        h = stack(eq(r"\delta H = \delta\varphi\,\{H,\ \n\cdot\LL\} = 0", 48), eq(r"\Downarrow", 44),
                  eq(r"\frac{d}{dt}(\n\cdot\LL) = \{\n\cdot\LL,\ H\} = 0", 48), buff=0.4, at=[0, 0.3, 0], left=False)
        l1 = jp("回転対称性", 26, MUTE).next_to(h[0], LEFT, buff=0.6); l2 = jp("保存則", 26, MUTE).next_to(h[2], LEFT, buff=0.6)
        self.say("3d", [Write(h[0]), FadeIn(l1)], 2.4, [FadeIn(h[1]), Write(h[2]), FadeIn(l2)], 0.8, Create(box(h[2])))
        self.wipe()
        c1, c2 = Cam(35, 24, 1.15, [-3.6, 0.6, 0]), Cam(35, 24, 1.15, [3.6, 0.6, 0])
        s = ValueTracker(0)
        def M(o):
            t = s.get_value(); return rot(o[1], PI/2*np.clip(t-1, 0, 1)) @ rot(o[0], PI/2*np.clip(t, 0, 1))
        def axes(c):
            g = VGroup()
            for q, n_ in (([1.9, 0, 0], "x"), ([0, 1.9, 0], "y"), ([0, 0, 1.6], "z")):
                q = np.array(q); g.add(DashedLine(c([0, 0, 0]), c(q), color=MUTE, stroke_width=2), eq(n_, 30).move_to(c(q*1.13)))
            return g
        t1 = jp("x 軸 90° → y 軸 90°", 28).move_to([-3.6, -1.9, 0]); t2 = jp("y 軸 90° → x 軸 90°", 28).move_to([3.6, -1.9, 0])
        b1, b2 = always_redraw(lambda: brick(c1, M("xy"))), always_redraw(lambda: brick(c2, M("yx")))
        ne = eq(r"\neq", 70).move_to([0, 0.6, 0])
        self.add(axes(c1), axes(c2), b1, b2, t1, t2)
        self.say("3e", 2.0, to(s, 1, 1.8, smooth), 0.3, to(s, 2, 1.8, smooth), FadeIn(ne, scale=1.4))
        for b in (b1, b2): b.clear_updaters()
        old = Group(*[m for m in self.mobjects if m not in (self.head, self.sub)])
        self.play(old.animate.scale(0.62).move_to([0, 1.5, 0]), run_time=0.8)
        z = VGroup(eq(r"\{\Lx,\Ly\} = \Lz", 46), eq(r"\{\Ly,\Lz\} = \Lx", 46), eq(r"\{\Lz,\Lx\} = \Ly", 46)).arrange(RIGHT, buff=0.7).move_to([0, -1.5, 0])
        self.say("3f", LaggedStart(*[Write(q) for q in z], lag_ratio=0.3, run_time=2.4), 0.8, Create(box(z)))
        self.wipe(self.sub)


class S04(Base):
    def construct(self):
        self.header("3. 量子論へ ― 正準量子化")
        hc, hq = jp("古典論", 32, CP, "BOLD").move_to([-3.7, 2.3, 0]), jp("量子論", 32, CL, "BOLD").move_to([3.3, 2.3, 0])
        c = [eq(r"\{r_i,\,p_j\} = \delta_{ij}", 46).move_to([-3.7, 1.0, 0]), eq(r"\{A,B\}", 46).move_to([-3.7, -0.8, 0])]
        q = [eq(r"[\hat r_i,\,\hat p_j] = i\hbar\,\delta_{ij}", 46).move_to([3.3, 1.0, 0]), eq(r"\frac{1}{i\hbar}\,[\hat A,\hat B]", 46).move_to([3.3, -0.8, 0])]
        ar = [Arrow([-1.2, y, 0], [0.6, y, 0], color=CY, buff=0) for y in (1.0, -0.8)]
        self.say("4a", [FadeIn(hc), FadeIn(c[0]), FadeIn(c[1])], 0.8, [FadeIn(hq), GrowArrow(ar[0]), GrowArrow(ar[1])], Write(q[0]), Write(q[1]))
        self.wipe()
        p = eq(r"\hP = -i\hbar\nabla", 50).move_to([0, 2.3, 0])
        l = eq(r"\hL = \hR\times\hP = -i\hbar\,\R\times\nabla", 60).move_to([0, 0.8, 0]); bl = box(l, CL)
        self.say("4b", 0.3, Write(p), 2.8, Write(l, run_time=2), Create(bl))
        x = stack(eq(r"\hLx = \hat y\,\hat p_z - \hat z\,\hat p_y", 46),
                  eq(r"[\hat y,\hat p_z] = [\hat z,\hat p_y] = 0 \;\Rightarrow\; \hat y\,\hat p_z = \hat p_z\,\hat y,\quad \hLx^\dagger = \hLx", 40),
                  buff=0.4, at=[0, -1.3, 0], left=False)
        self.say("4c", Write(x[0]), 1.2, Write(x[1], run_time=1.5))
        self.wipe()
        cam = Cam(25, 24, 1.9, [-4.3, -1.3, 0]); f = 0.95; th = 0.8; R = 1.75
        P = np.array([R*np.sin(th)*np.cos(f), R*np.sin(th)*np.sin(f), R*np.cos(th)]); Q = P*[1, 1, 0]; o = np.zeros(3)
        fig = VGroup(*[VGroup(vec(cam(o), cam(np.array(v)*1.7), MUTE, 3), eq(n_, 32).move_to(cam(np.array(v)*1.85)))
                       for v, n_ in (([1, 0, 0], "x"), ([0, 1, 0], "y"), ([0, 0, 1.05], "z"))],
                     vec(cam(o), cam(P), CR), DashedLine(cam(o), cam(Q), color=MUTE), DashedLine(cam(P), cam(Q), color=MUTE), Dot(cam(P), 0.1),
                     cam.curve(lambda t: 0.6*np.array([np.cos(t), np.sin(t), 0]), 0, f, 20, stroke_color=CY, stroke_width=5),
                     eq(r"\textcolor{cy}{\varphi}", 40).move_to(cam([0.85*np.cos(f/2), 0.85*np.sin(f/2), 0])),
                     cam.curve(lambda t: 0.55*np.array([np.sin(t)*np.cos(f), np.sin(t)*np.sin(f), np.cos(t)]), 0, th, 20, stroke_color=FG, stroke_width=3),
                     eq(r"\theta", 36).move_to(cam(0.78*np.array([np.sin(th/2)*np.cos(f), np.sin(th/2)*np.sin(f), np.cos(th/2)]))))
        es = stack(eq(r"x = r\sin\theta\cos\varphi,\quad y = r\sin\theta\sin\varphi", 36),
                   eq(r"\frac{\partial}{\partial\varphi} = x\frac{\partial}{\partial y} - y\frac{\partial}{\partial x}", 42),
                   eq(r"\hLz = -i\hbar\,\frac{\partial}{\partial\varphi}", 58), buff=0.45, at=[2.9, 0.2, 0])
        self.say("4d", [FadeIn(fig), FadeIn(es[0])], 0.4, Write(es[1]), Write(es[2]), Create(box(es[2], CL), run_time=0.7))
        self.wipe()
        O = np.array([-4.2, 0.2, 0]); al = ValueTracker(0)
        psi = lambda t: 1.15*np.exp(3*(np.cos(t-0.3)-1))
        def ring(shift, col, w, op=0.0):
            t = np.linspace(0, TAU, 200); rr = 1.25 + psi(t-shift)
            return VMobject(stroke_color=col, stroke_width=w, fill_color=col, fill_opacity=op).set_points_as_corners([O+rr[i]*np.array([np.cos(t[i]), np.sin(t[i]), 0]) for i in range(200)])
        base = VGroup(Circle(1.25, color=MUTE, stroke_width=1.5).move_to(O), ring(0, MUTE, 3))
        mv = always_redraw(lambda: ring(al.get_value(), CL, 5))
        arc = always_redraw(lambda: Arc(0.8, 0.3, max(al.get_value(), 0.01), arc_center=O, color=CY, stroke_width=5))
        la = eq(r"\textcolor{cy}{\alpha}", 40).move_to(O+0.45*np.array([np.cos(1.1), np.sin(1.1), 0]))
        lb = VGroup(eq(r"\psi(\varphi)", 34).move_to(O+[2.5, -0.75, 0]))
        us = stack(eq((r"\psi(\varphi-\textcolor{cy}{\alpha})", r"= \sum_{n=0}^{\infty}\frac{(-\textcolor{cy}{\alpha})^n}{n!}\frac{\partial^n\psi}{\partial\varphi^n}"), 40),
                   eq(r"= e^{-i\textcolor{cy}{\alpha}\hLz/\hbar}\,\psi(\varphi)", 50), buff=0.5, at=[2.8, 0.2, 0])
        cont(us[0], us[1])
        self.add(base, lb, mv, arc)
        self.say("4e", [al.animate(run_time=2.6).set_value(1.7), FadeIn(la), Write(us[0], run_time=2.2)], Write(us[1], run_time=1.6), Create(box(us[1], CL)))
        self.wipe()
        a = VGroup(jp("古典論", 30, CP, "BOLD"), eq(r"\delta\R = \delta\varphi\,\{\R,\ \n\cdot\LL\}", 46)).arrange(RIGHT, buff=0.8)
        b = VGroup(jp("量子論", 30, CL, "BOLD"), eq(r"\psi \;\to\; e^{-i\alpha\,\n\cdot\hL/\hbar}\,\psi", 46)).arrange(RIGHT, buff=0.8)
        VGroup(a, b).arrange(DOWN, buff=0.9, aligned_edge=LEFT).move_to([0, 0.2, 0])
        self.say("4f", FadeIn(a), 0.4, FadeIn(b))
        self.wipe(self.sub)
