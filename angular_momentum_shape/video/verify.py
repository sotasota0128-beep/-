"""映像に使った計算と、式・グラフ・3D の対応を確かめる。"""
import numpy as np
from scipy.special import genlaguerre, sph_harm_y
from scipy.integrate import solve_ivp
import physics as ph, render as V
ok = []
def check(s, c): ok.append(bool(c)); print("PASS" if c else "FAIL", s)
def same(f, g): return 1-abs(f@g)/np.linalg.norm(f)/np.linalg.norm(g) < 1e-10
t = np.linspace(.01, np.pi-.01, 500)
check("R が標準の水素動径関数に比例 (n≤4)", all(same(ph.R(r, n, l), r**l*np.exp(-r/n)*genlaguerre(n-l-1, 2*l+1)(2*r/n)) for n in range(1, 5) for l in range(n) for r in [np.linspace(.01, 45, 500)]))
check("Θ が球面調和関数に比例 (l≤3)", all(same(ph.Th(t, l, m), sph_harm_y(l, m, t, 0).real) for l in range(4) for m in range(l+1)))
def ode(f, x, y, d): return solve_ivp(f, (x[0], x[-1]), [y, d], t_eval=x, rtol=1e-10, atol=1e-12).y[0]
e = []
for n in (3.7, 4.3):
    x = np.linspace(.5, 44, 300); u = lambda r: r*ph.R(r, n, 2); y = ode(lambda r, s: [s[1], 2*(ph.Veff(r, 2)+.5/n**2)*s[0]], x, u(.5), (u(.5+1e-5)-u(.5-1e-5))/2e-5); e.append(abs(y/u(x)-1).max() if n < 4 else abs(y-u(x)).max()/abs(u(x)).max())
x = np.linspace(.3, 3.1, 300); g = lambda q: ph.Th(np.atleast_1d(q), 2.4, 1); y = ode(lambda q, s: [s[1], (1/np.sin(q)**2-2.4*3.4)*s[0]-s[1]/np.tan(q)], x, g(.3)[0], (g(.3+1e-5)-g(.3-1e-5))[0]/2e-5); e.append(abs(y-g(x)).max()/abs(g(x)).max())
check(f"半端な ν=3.7, 4.3 と ℓ=2.4 の曲線が微分方程式の数値解と一致 (最大誤差 {max(e):.0e})", max(e) < 1e-3)
big = lambda n: [abs(q*ph.R(q, n, 2)) for q in (50., 100., 200.)]; pole = [abs(g(np.pi-d))[0] for d in (.3, .1, .03)]
check("ν=3.7, 4.3 は外側で、ℓ=2.4 は南極で増え続け、ν=4 は 0 に収まる", all(big(n)[0] < big(n)[1]/10 < big(n)[2]/100 for n in (3.7, 4.3)) and big(4)[2] < 1e-9*big(4)[0] and pole[0]*2.5 < pole[1] and pole[1]*2.5 < pole[2])
check("E=V_eff となる距離 3.35, 28.65 a₀ / 壁の角度 24.1°", np.allclose(ph.Veff(np.array(ph.turn(4, 2)), 2), -1/32) and np.isclose(1/np.sin(V.WALL(2))**2, 6))
check("球の節 r=12 a₀, 赤道の節 90°", abs(ph.R(12., 4, 2)) < 1e-12 and abs(ph.Th(np.array([np.pi/2]), 2, 1))[0] < 1e-12)
def signs(y): y = y[abs(y) > 1e-9*abs(y).max()]; return int((np.diff(np.sign(y)) != 0).sum())
check("6つの状態で 球の節+円錐の節+|m| = n-1 = 3", all(signs(ph.R(np.linspace(.01, 60, 9000), 4, l)) == 3-l and signs(ph.Th(t, l, m)) == l-m for l, m in V.TILES))
# シェーダの規格化: 各因子の最大値がちょうど 1
def sh(n, l, m):
    q, z = np.linspace(0, 2*ph.box(n, l)/n, 9001), np.linspace(0, 1, 3001); Rm, Tm = V.norms(n, l, m)
    return abs(q**l*np.exp(-q/2)*np.polyval(ph.coR(n, l)[::-1], q)).max()/Rm, abs((2*np.sqrt(z*(1-z)))**m*np.polyval(ph.coT(l, m)[::-1], z)).max()/Tm
check("3D の明るさの規格化 (全状態で最大=1)", np.allclose([sh(4, l, m) for l, m in V.TILES], 1, atol=1e-3))
# 描画結果: 光る球面 (r=12 a₀) の輪郭の半径を画像から測り、遠近法の計算値と比べる
d = (V.solid(900, -45, 0, w=(1, 0, 0), act=1, val=12.).astype(int)-V.solid(900, -45, 0, w=(1, 0, 0)).astype(int)).max(2)[450]; hit = np.where(d > 12)[0]; q = 12/V.B4
check(f"3D の球面の輪郭 {(hit[-1]-hit[0]+1)/2:.1f} px / 計算値 {3.5*450*q/np.sqrt(16-q*q):.1f} px", abs((hit[-1]-hit[0]+1)/2-3.5*450*q/np.sqrt(16-q*q)) < 2)
check("画面の文字・台本の行数が一致", len(V.LINES) == len(V.DUR) == 20)
print(f"{sum(ok)}/{len(ok)} passed"); raise SystemExit(not all(ok))
