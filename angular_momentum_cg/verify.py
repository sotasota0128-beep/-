"""映像に使った波動関数・流れ・波束が、主張どおりの物理になっているかを確かめる。"""
import re
import numpy as np
from scipy.special import sph_harm_y, factorial
import render as R, shaders
ok = []
def check(n, c): ok.append(bool(c)); print(("PASS " if c else "FAIL ")+n)
trap = lambda y, x: np.sum((y[1:]+y[:-1])*np.diff(x))/2

def radial(n, l, r):
    c, _ = R.state(n, l, l); q = 2*r/n; return q**l*np.exp(-q/2)*sum(a*q**k for k, a in enumerate(c))
r = np.linspace(1e-3, 90, 90001); d = r[1]-r[0]; good = True
for n, l in ((2, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)):
    u = r*radial(n, l, r); L = -(u[2:]-2*u[1:-1]+u[:-2])/d**2/2+(l*(l+1)/(2*r[1:-1]**2)-1/r[1:-1])*u[1:-1]
    good &= np.abs(L+u[1:-1]/(2*n*n))[50:].max() < 1e-4*np.abs(u).max()
check("動径関数がシュレーディンガー方程式 (E=-1/2n²) を満たす", good)
# シェーダ内の角度関数を抜き出し、球面調和関数に比例することを確認
src = re.search(r"float leg\(.*?\n return m==0.*?;}", shaders.CLOUD, re.S).group(0); th = np.linspace(.05, 3.09, 400); c, s = np.cos(th), np.sin(th)
F = {(0,0): "1.", (1,0): "c", (1,1): "s", (2,0): ".5*(3.*c*c-1.)", (2,1): "s*c", (2,2): "s*s", (3,3): "s*s*s"}
check("シェーダの角度関数 ∝ Y_lm", all(e in src and abs(np.corrcoef(eval(e)*np.ones_like(c)+0, sph_harm_y(l, m, th, 0).real)[0, 1]) > 1-1e-9 if l else True for (l, m), e in F.items()))
# 確率流 j = Im(ψ*∇ψ): φ成分の符号は m の符号、div j = 0 (定常)
def psi(p, n, l, m):
    q = np.linalg.norm(p); return radial(n, l, q)*sph_harm_y(l, m, np.arccos(p[2]/q), np.arctan2(p[1], p[0]))
def j(p, *a):
    e = 1e-4*np.eye(3); g = np.array([(psi(p+k, *a)-psi(p-k, *a))/2e-4 for k in e]); return (np.conj(psi(p, *a))*g).imag
p = np.array([1.3, .7, .4]); ph = np.array([-p[1], p[0], 0])/np.hypot(p[0], p[1]); rho = np.hypot(p[0], p[1]); good = True
for m in (-1, 0, 1):
    v = j(p, 2, 1, m)/abs(psi(p, 2, 1, m))**2; good &= np.allclose(v, m/rho*ph, atol=1e-6)
check("流れの速度 = ħm/(Mρ) φ方向 (m=0 では 0)", good)
def hole(l):   # 中心から見て、確率密度が最初の極大の 10% に達する半径
    D = radial(4, l, r)**2; k = np.argmax((D[1:-1] > D[:-2]) & (D[1:-1] >= D[2:]))+1; return r[np.argmax(D > .1*D[k])]
hs = [hole(l) for l in (1, 2, 3)]; D0 = radial(4, 0, r)**2
check("n=4: 中心の確率密度は l=0 で最大、l≧1 では穴が開き、半径 [a₀] が広がる "+", ".join(f"{x:.2f}" for x in hs), D0.argmax() == 0 and hs[0] < hs[1] < hs[2])
sl = [np.polyfit(np.log(r[9:60]), np.log(radial(4, l, r)[9:60]**2), 1)[0] for l in range(4)]
check("中心付近で |R|² ∝ r^{2l}: 指数 "+", ".join(f"{x:.2f}" for x in sl), np.allclose(sl, [0, 2, 4, 6], atol=.1))
# 波束: 古典周期で一周 / 古典半径 n²a₀
cen = lambda t: (lambda D: np.angle((D.sum(0)*np.exp(1j*R.PG)).sum()))(R.packet_density(R.SIG, t))
check(f"波束は 1/4 周期で {np.degrees(cen(.25)-cen(0)):.1f}° 進む (上から見て左回り)", abs(np.degrees(cen(.25)-cen(0))-90) < 3)
D = R.packet_density(R.SIG, 0).sum(1)*R.RG**2; check(f"波束の平均半径/n²a₀ = {(D*R.RG).sum()/D.sum():.3f}", abs((D*R.RG).sum()/D.sum()-1) < .02)
D = R.packet_density(R.SIG, 1.0).sum(0); z = abs((D*np.exp(1j*R.PG)).sum()/D.sum()); check(f"一周後も局在 (角度の広がり {np.degrees(np.sqrt(-2*np.log(z))):.0f}°)", z > .8)
s2 = 1-np.linspace(0, .2, 50)**2
check("θ分布を l=99 で代表させた誤差 (l=94〜104) < 6%", max(np.abs(s2**l-s2**99).max() for l in (94, 104)) < .06)
# 輪: 端のずれは整数の m でのみ 0
check("輪の波は m が整数のときだけ閉じる", abs(np.cos(2*np.pi*3)-1) < 1e-12 and abs(np.cos(2*np.pi*2.5)+1) < 1e-12)
print(f"{sum(ok)}/{len(ok)} passed"); raise SystemExit(not all(ok))
