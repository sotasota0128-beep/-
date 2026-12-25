"""映像の物理と、論証の各段階を独立な方法で確かめる。"""
import re
import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
import physics as p, render as V, engine as E
ok = []
def check(s, c): ok.append(bool(c)); print("PASS" if c else "FAIL", s)
X = V.X
# ---- 二重スリット ----
n = 2**15; x = (np.arange(n)-n/2)*60/n; k = 2*np.pi*np.fft.fftfreq(n, 60/n); kz = np.sqrt(np.maximum(p.K**2-k**2, 0)+0j)
full = lambda y: np.interp(X, x, abs(np.fft.ifft(np.fft.fft(p.psi1(x, 0, -1)+p.psi1(x, 0, 1))*np.exp(1j*kz*y)*(abs(k) < p.K)))**2)
f, g = full(p.D), p.n12(X); check(f"近軸解と、近似なしの定常シュレーディンガー方程式の数値解の重なり {np.sqrt(f)@np.sqrt(g)/np.sqrt(f.sum()*g.sum()):.4f}", np.sqrt(f)@np.sqrt(g)/np.sqrt(f.sum()*g.sum()) > .99)
y = 5.; h = 1e-3; q = X[(abs(X) < 3)]; ps = lambda x, y: p.psi1(x, y, 1); r = 2j*p.K*(ps(q, y+h)-ps(q, y-h))/2/h+(ps(q+h, y)-2*ps(q, y)+ps(q-h, y))/h**2; check(f"ψ が近軸方程式 2ik∂ψ/∂y+∂²ψ/∂x²=0 を満たす (残差 {abs(r).max():.0e})", abs(r).max() < 1e-3)
fx = lambda a: X[(X > a-.35) & (X < a+.35)]; m = lambda F: fx(p.XD)[np.argmin(F[(X > p.XD-.35) & (X < p.XD+.35)])]
i = np.argmin(abs(X-m(f))); check(f"近似なしの解でも最初の暗い縞で不等式が破れる: N12/N1 = {f[i]/p.n1(X[i]):.2f} (近軸解 {p.n12(p.XD)/p.n1(p.XD):.2f})", f[i] < .3*p.n1(X[i]) and p.n12(p.XD) < .3*p.n1(p.XD))
check("古典の予言は全位置で N1+N2 ≥ N1", np.all(p.n1(X)+p.n2(X) >= p.n1(X))); check(f"総数は保存: ∫N12/∫(N1+N2) = {g.sum()/(p.n1(X)+p.n2(X)).sum():.3f}", abs(g.sum()/(p.n1(X)+p.n2(X)).sum()-1) < .02)
check(f"縞の間隔 {p.FR:.3f} / λD/d = {p.LAM*p.D/2:.3f}", abs(p.FR/(p.LAM*p.D/2)-1) < .02)
ks = lambda s, F: stats.kstest(s, lambda v: np.interp(v, X, np.cumsum(F)/F.sum())).pvalue
a, b = ks(V.Q_X, g), ks(V.C_X, p.n1(X)+p.n2(X)); check(f"着弾点の標本が分布に従う (KS検定 p={a:.2f}, {b:.2f})。縞の標本は古典の分布を棄却 (p={ks(V.Q_X, p.n1(X)+p.n2(X)):.0e})", a > .01 and b > .01 and ks(V.Q_X, p.n1(X)+p.n2(X)) < 1e-10)
src = open("engine.py").read(); fn = re.findall(r"vec2 cx.*?return cx\(z,S\);}", src, re.S); assert fn[0] == fn[1]
t = E.ctx.texture((256, 256), 4, dtype="f4"); fb = E.ctx.framebuffer([t]); pr = E.P(E.QV, "uniform float K,SIG,A;in vec2 u;out vec4 o;"+fn[0]+"void main(){o=vec4(psi(vec2(u.x*8.-4.,u.y*12.)),0,1);}"); [pr[k].__setattr__("value", v) for k, v in dict(K=p.K, SIG=p.SIG, A=p.A).items()]
E.ctx.disable(E.moderngl.BLEND | E.moderngl.DEPTH_TEST); fb.use(); E.ctx.vertex_array(pr, [(E.Q, "2f", "q")]).render(E.moderngl.TRIANGLE_STRIP); d = np.frombuffer(t.read(), "f4").reshape(256, 256, 4); c = (np.arange(256)+.5)/256; xx, yy = np.meshgrid(c*8-4, c*12)
e = abs(d[..., 0]+1j*d[..., 1]-p.psi1(xx, yy, -1)-p.psi1(xx, yy, 1)).max(); check(f"描画プログラム内の ψ が数式と一致 (最大誤差 {e:.0e})", e < 1e-3)
# ---- シュテルン＝ゲルラッハ ----
al, G = p.Q, 400.    # al: μz=μ のときの加速度, G: 歳差の速さ (B0 で決まる), 勾配/B0 は 0.05
def rhs(t, s):
    x, z, vx, vz, m = s[0], s[1], s[2], s[3], s[4:7]; on = t < p.L; B = np.array([-.05*x, 0, 1+.05*z])*on; return [vx, vz, -al*m[0]*on, al*m[2]*on, *(G*np.cross(m, B))]
e = 0
for c in (.75, .1, -.6): s = np.sqrt(1-c*c); q = solve_ivp(rhs, (0, p.L), [.3, 0, 0, 0, s, 0, c], rtol=1e-8, atol=1e-10, max_step=.004).y[:, -1]; z = q[1]+q[3]*(p.S-p.L); xx = q[0]+q[2]*(p.S-p.L)-.3; e = max(e, abs(z-float(p.defl(p.S, c))), abs(xx))
check(f"∇·B=0 の磁場と歳差を含む運動方程式でも、ずれは z ∝ μz、横ずれは平均して消える (差 ≤ {e:.3f}, 全体 ±{p.ZMAX})", e < .05)
w = V.rng.normal(size=(200000, 3)); w = w[:, 2]/np.linalg.norm(w, axis=1); check(f"一様な向き → μz は一様分布 (KS p={stats.kstest(w, 'uniform', (-1, 2)).pvalue:.2f})", stats.kstest(w, "uniform", (-1, 2)).pvalue > .01)
N = 1024; z = (np.arange(N)-N/2)*20/N; kk = 2*np.pi*np.fft.fftfreq(N, 20/N); M = 200.; psi = [np.exp(-z**2/(4*.25**2))/2**.5+0j for _ in (1, -1)]; dt = .01
for j in range(int(p.S/dt)):
    for u, sg in enumerate((1, -1)): F = M*al*sg*(j*dt < p.L); psi[u] = np.exp(.5j*F*z*dt)*np.fft.ifft(np.exp(-.5j*kk**2*dt/M)*np.fft.fft(np.exp(.5j*F*z*dt)*psi[u]))
rho = [abs(u)**2 for u in psi]; cen = [float((z*r).sum()/r.sum()) for r in rho]; tot = sum(rho); check(f"パウリ方程式の数値解: 中心 {cen[0]:.2f}, {cen[1]:.2f} の二つに分離し、中央の密度は山の {tot[N//2]/tot.max():.0e}", np.allclose(cen, [1.6, -1.6], atol=.02) and tot[N//2] < 1e-2*tot.max())
Sx, Sy, Sz = np.array([[0, 1], [1, 0]])/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([1, -1])/2; up, xp = np.array([1, 0]), np.array([1, 1])/2**.5
check("三台の連続測定: |<↑x|↑z>|²=|<↑z|↑x>|²=|<↓z|↑x>|²=1/2, [Sx,Sz]=-iħSy", np.allclose([(up@xp)**2, (np.array([0, 1])@xp)**2], .5) and np.allclose(Sx@Sz-Sz@Sx, -1j*Sy))
k3 = (V.P_S[0] > 0) & (V.P_S[1] > 0); u3 = (V.P_S[2][k3] > 0).mean(); check(f"映像の三台目: 上 {u3:.2f} / 下 {1-u3:.2f} (n={k3.sum()})", abs(u3-.5) < 3*.5/np.sqrt(k3.sum()))
seg = V.E.np.array(V.FL); mid, dr = seg.mean(1), seg[:, 1]-seg[:, 0]; B = np.c_[-.55*mid[:, 0], 0*mid[:, 0], 1+.55*mid[:, 2]]; s = np.linalg.norm(np.cross(dr, B), axis=1)/np.linalg.norm(dr, axis=1)/np.linalg.norm(B, axis=1); check(f"描いた磁力線が B に平行 (最大のずれ {np.degrees(s.max()):.2f}°)", s.max() < .01)
check(f"実物の規模 {p.ZREAL*1e3:.3f} mm", abs(p.ZREAL-1.09e-4) < 1e-6)
print(f"{sum(ok)}/{len(ok)} passed"); raise SystemExit(not all(ok))
