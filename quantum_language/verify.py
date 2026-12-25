"""数学・物理の主張と、映像に使った数値・標本を確かめる。"""
import numpy as np, sympy as sy
from scipy import stats
import physics as p, render as V
ok = []
def check(s, c): ok.append(bool(c)); print("PASS" if c else "FAIL", s)
R = np.random.default_rng(0); cv = lambda n=3: R.normal(size=n)+1j*R.normal(size=n); H = p.HM; h = sy.Rational(1, 2)
Hs = sy.Matrix([[1, -h, 0], [-h, 1, -h], [0, -h, 1]]); ev = sorted(Hs.eigenvals(), key=float)
check(f"固有値の厳密解 {ev}", [sy.simplify(a-b) for a, b in zip(ev, (1-1/sy.sqrt(2), 1, 1+1/sy.sqrt(2)))] == [0, 0, 0] and np.allclose([float(e) for e in ev], p.EN))
r = 1/sy.sqrt(2); Vs = sy.Matrix([[h, r, h], [r, 0, -r], [h, -r, h]]); check("固有ベクトルの厳密解: H|n>=E|n>, <m|n>=δ", sy.simplify(Hs*Vs.T-Vs.T*sy.diag(*ev)) == sy.zeros(3) and sy.simplify(Vs*Vs.T) == sy.eye(3) and np.allclose(np.array(Vs, float), p.VN))
c = Vs*sy.Matrix([1, 0, 0]); P = [sy.simplify(q**2) for q in c]; m = sy.simplify(sum(a*b for a, b in zip(P, ev))); v = sy.simplify(sum(a*(b-m)**2 for a, b in zip(P, ev)))
check(f"箱1の状態: 係数 {list(c)}, 確率 {P}, 期待値 {m}, 分散 {v}", P == [h/2, h, h/2] and m == 1 and v == h/2 and [sy.simplify((b-m)**2) for b in ev] == [h, 0, h])
A, B = R.normal(size=(2, 3, 3)); A = A+1j*B; A = A+A.conj().T; w, U = np.linalg.eigh(A); check("一般の複素エルミート行列でも、固有値は実数で、固有ベクトルは正規直交に選べる", np.allclose(np.linalg.eigvals(A).imag, 0, atol=1e-10) and np.allclose(U.conj().T@U, np.eye(3)))
s = cv(); s /= np.linalg.norm(s); mu = np.vdot(s, A@s).real; q = abs(U.conj().T@s)**2; sd = np.sqrt(q@w**2-(q@w)**2); check("H|ψ>=<H>|ψ>+σ|ψ⊥> と <ψ|H|ψ>=ΣE|<n|ψ>|² (複素の一般の場合)", np.isclose(np.linalg.norm(A@s-mu*s), sd) and np.isclose(np.vdot(s, A@s-mu*s), 0) and np.isclose(mu, q@w))
check("映像の標準偏差の計算 (0.5 → 0)", np.isclose(p.sd(p.B1), .5) and np.isclose(p.SD, .5) and p.sd(V.v4(0)) > .499 and p.sd(V.v4(7)) < 1e-12)
x, y, z = cv(), cv(), cv(); a, b = 1.3-.4j, -.2+.9j; I = np.vdot; check("内積の公理: 線形性, <φ|ψ>=<ψ|φ>*, 正定値。係数は <n|ψ>", np.isclose(I(x, a*y+b*z), a*I(x, y)+b*I(x, z)) and np.isclose(I(x, y), I(y, x).conj()) and I(x, x).real > 0 and np.allclose(U@(U.conj().T@x), x))
e = np.array([1, 1j]); check(f"(1, i): 共役なし {(e*e).sum().real:.0f}, 共役あり {I(e, e).real:.0f}", (e*e).sum() == 0 and I(e, e) == 2)
check("ブラ: α|φ> に対応するのは α*<φ|。ブラの和も線形な写像", np.isclose(I(a*x, y), a.conjugate()*I(x, y)) and np.isclose((a*x.conj()+b*z.conj())@y, a*I(x, y)+b*I(z, y)))
check(f"<φ|ψ> = {sy.Rational(2, 3)**2+2*sy.Rational(1, 3)*sy.Rational(2, 3)} = 映像の終点, 面は8枚", sy.Rational(2, 3)**2+2*sy.Rational(2, 9) == sy.Rational(8, 9) and np.isclose(p.PHI@p.PSI, 8/9) and np.allclose([np.linalg.norm(p.PSI), np.linalg.norm(p.PHI)], 1) and np.allclose([p.PHI@(p.PSI*k/8) for k in range(9)], np.arange(9)/9) and V.Q8(7.4) == 1)
class Rec:
    def seg(s, *a, **k): pass
    def mesh(s, *a, **k): s.c = getattr(s, "c", [])+[a[1][:3, 3]]
f = V.f3(3.); o = Rec(); V.planes(o, f, -3, 5, .25, 2.9); check("描いた面の上で <φ|v> = k/4 (面の間隔は 1/(4|φ|))", np.allclose([f@(q/V.U) for q in o.c], np.arange(-3, 6)*.25))
n6 = np.bincount(V.L6, minlength=3); pv = stats.chisquare(n6, p.PN*V.N6).pvalue; check(f"測定の標本 {n6} が確率 1/4, 1/2, 1/4 に従う (χ² p={pv:.2f}), 平均 {V.RM[-1]:.3f}, 標準偏差 {p.EN[V.L6].std():.3f}", pv > .01 and abs(V.RM[-1]-1) < 3*.5/V.N6**.5)
g = (np.arange(200000)+.5)/200000; k = (np.arange(96)+.5)/96; check(f"波動関数の規格化 ∫|ψ|²dx = {np.mean(p.wave(g)**2):.4f}, 96個の箱で Σ|c|² = {np.mean(p.wave(k)**2):.4f}", abs(np.mean(p.wave(g)**2)-1) < 1e-3 and abs(np.mean(p.wave(k)**2)-1) < 1e-2)
al = (V.SP*(V.SP@H)).sum(1)/np.linalg.norm(V.SP@H, axis=1); d = np.max(abs(V.SP@p.VN.T), 1); check(f"黄色に塗った矢印 ({(al > .992).sum()}本/900) は、どれも固有ベクトルの近く (最大 {np.degrees(np.arccos(d[al > .992].min())):.0f}°)", np.allclose(np.linalg.norm(V.SP, axis=1), 1) and np.degrees(np.arccos(d[al > .992].min())) < 25)
t = np.linspace(0, 12, 500); check("回転させた状態の長さは常に 1、三つの確率の和も 1", np.allclose([np.linalg.norm(V.rotv(u)) for u in t], 1) and np.allclose([((p.VN@V.rotv(u))**2).sum() for u in t], 1))
x_ = np.array([V.SX(n) for n in range(3)])/4.4; check("てんびん: 重心が期待値、重心まわりの慣性モーメントが分散", np.isclose(p.PN@x_, 0) and np.isclose(p.PN@x_**2, .25))
print(f"{sum(ok)}/{len(ok)} passed"); raise SystemExit(not all(ok))
