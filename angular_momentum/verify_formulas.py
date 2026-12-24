"""動画に現れる数式を記号計算・数値計算で検証する。"""
import sympy as sp
from sympy import I, sin, cos, diff, simplify, symbols, Matrix, Rational as R

ok = []
def check(name, cond):
    ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name)

x, y, z = q = symbols("x y z", real=True)
p = symbols("p_x p_y p_z", real=True)
n = Matrix(symbols("n_x n_y n_z", real=True)); a = Matrix(symbols("a_x a_y a_z", real=True))
h = symbols("hbar", positive=True)
r_, p_ = Matrix(q), Matrix(p)
L = r_.cross(p_)

# --- 古典 ---
def pb(A, B): return sp.expand(sum(diff(A, q[i])*diff(B, p[i]) - diff(A, p[i])*diff(B, q[i]) for i in range(3)))
check("L_x = y p_z - z p_y (巡回)", L == Matrix([y*p[2]-z*p[1], z*p[0]-x*p[2], x*p[1]-y*p[0]]))
check("原点移動 L' = L - a×p", sp.expand((r_-a).cross(p_) - (L - a.cross(p_))) == sp.zeros(3, 1))
nL = n.dot(L)
check("{r, n·L} = n×r", all(sp.expand(pb(q[i], nL) - n.cross(r_)[i]) == 0 for i in range(3)))
check("{p, n·L} = n×p", all(sp.expand(pb(p[i], nL) - n.cross(p_)[i]) == 0 for i in range(3)))
check("{L_x,L_y}=L_z (巡回)", all(sp.expand(pb(L[i], L[(i+1) % 3]) - L[(i+2) % 3]) == 0 for i in range(3)))
V = sp.Function("V"); m0 = symbols("M", positive=True)
H = p_.dot(p_)/(2*m0) + V(sp.sqrt(x**2+y**2+z**2))
check("中心力: {L,H}=0", all(simplify(pb(L[i], H)) == 0 for i in range(3)))

# --- 量子: 直交座標で一般の f, V に作用 ---
f = sp.Function("f")(x, y, z); W = sp.Function("W")(x, y, z)
P = [lambda g, i=i: -I*h*diff(g, q[i]) for i in range(3)]
Lq = [lambda g, i=i: q[(i+1) % 3]*P[(i+2) % 3](g) - q[(i+2) % 3]*P[(i+1) % 3](g) for i in range(3)]
Lrev = [lambda g, i=i: P[(i+2) % 3](q[(i+1) % 3]*g) - P[(i+1) % 3](q[(i+2) % 3]*g) for i in range(3)]
com = lambda A, B, g: A(B(g)) - B(A(g))
check("順序の曖昧さなし", all(sp.expand(Lq[i](f)-Lrev[i](f)) == 0 for i in range(3)))
check("[L_x,L_y]=iħL_z (巡回)", all(sp.expand(com(Lq[i], Lq[(i+1) % 3], f) - I*h*Lq[(i+2) % 3](f)) == 0 for i in range(3)))
check("途中式 y[p_z,z]p_x + x[z,p_z]p_y", sp.expand(
    y*com(P[2], lambda g: z*g, P[0](f)) + x*com(lambda g: z*g, P[2], P[1](f)) - I*h*Lq[2](f)) == 0)
L2 = lambda g: sum(Lq[i](Lq[i](g)) for i in range(3))
check("[L²,L_i]=0", all(sp.expand(com(L2, Lq[i], f)) == 0 for i in range(3)))
check("[L,H] = [L,V] = -iħ r×∇V → d<L>/dt=<r×F>", all(sp.expand(
    com(Lq[i], lambda g: sum(P[j](P[j](g)) for j in range(3))/(2*m0) + W*g, f)
    - I*h*(-(r_.cross(Matrix([diff(W, s) for s in q])))[i])*f) == 0 for i in range(3)))
for s, nm in ((1, "+"), (-1, "-")):
    Ls = lambda g: Lq[0](g) + s*I*Lq[1](g)
    Lo = lambda g: Lq[0](g) - s*I*Lq[1](g)
    check(f"[L_z,L{nm}]={nm}ħL{nm}", sp.expand(com(Lq[2], Ls, f) - s*h*Ls(f)) == 0)
    check(f"L∓L{nm} = L²-L_z²∓ħL_z", sp.expand(Lo(Ls(f)) - (L2(f) - Lq[2](Lq[2](f)) - s*h*Lq[2](f))) == 0)

# --- 極座標 ---
t, ph, rr = symbols("theta phi r", positive=True)
sph = {x: rr*sin(t)*cos(ph), y: rr*sin(t)*sin(ph), z: rr*cos(t)}
g0 = x**3*y + 2*z**2*x - y*z + x*y*z   # 十分一般的な試験関数
G = g0.subs(sph)
LzS = lambda g: -I*h*diff(g, ph)
L2S = lambda g: -h**2*(diff(sin(t)*diff(g, t), t)/sin(t) + diff(g, ph, 2)/sin(t)**2)
LpS = lambda g: h*sp.exp(I*ph)*(diff(g, t) + I*cos(t)/sin(t)*diff(g, ph))
num = {t: R(7, 10), ph: R(13, 10), rr: R(11, 10), h: 1}
near0 = lambda e: abs(sp.N(e.subs(num), 30)) < 1e-20
check("L_z=-iħ∂φ", near0(Lq[2](g0).doit().subs(sph) - LzS(G)))
check("L² の極座標表示", near0(sp.expand(L2(g0)).subs(sph) - L2S(G)))
check("L+ = ħe^{iφ}(∂θ+i cotθ ∂φ)", near0((Lq[0](g0)+I*Lq[1](g0)).subs(sph) - LpS(G)))
good = True
for l in range(4):
    for m in range(-l, l+1):
        Y = sp.Ynm(l, m, t, ph).expand(func=True)
        good &= bool(near0(L2S(Y) - h**2*l*(l+1)*Y)) and bool(near0(LzS(Y) - h*m*Y))
check("L²Y=ħ²l(l+1)Y, L_zY=ħmY (l≤3)", good)
l = symbols("l", integer=True, positive=True)
check("L+ (sin^lθ e^{ilφ}) = 0", simplify(LpS(sin(t)**l*sp.exp(I*l*ph))) == 0)
al = symbols("alpha", real=True); mm = symbols("m", integer=True)
check("e^{-iαL_z/ħ}e^{imφ}=e^{im(φ-α)}", simplify(sp.exp(-I*al*mm)*sp.exp(I*mm*ph) - sp.exp(I*mm*(ph-al))) == 0)

# --- 固有値・数値 ---
lam, mu = symbols("lambda mu")
check("最小 m: l(l+1)=μ(μ-1) → μ=-l, l+1", set(sp.solve(l*(l+1)-mu*(mu-1), mu)) == {-l, l+1})
check("<Lx²+Ly²> の最小 (m=±l) = ħ²l", sp.expand(l*(l+1)-l**2) == l)
print("  √6 =", sp.N(sp.sqrt(6), 5), "/ 1 J·s ÷ ħ =", 1/1.054571817e-34)
print(f"\n{sum(ok)}/{len(ok)} passed"); raise SystemExit(0 if all(ok) else 1)
