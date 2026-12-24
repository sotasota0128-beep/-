"""図・アニメーションに使った計算が、画面の主張どおりかを数値で確かめる。"""
import numpy as np
from scipy.special import sph_harm_y
import scenes_a as A, scenes_b as B
ok = []
def check(n, c): ok.append(bool(c)); print(("PASS " if c else "FAIL ") + n)

# 2d: 塗った2つの扇形の面積が等しい (焦点から見た面積を数値積分)
e, w = 0.6, 0.7
def area(c):
    M = np.linspace(c-w/2, c+w/2, 4001); E = np.array([A.kepler(m, e) for m in M])
    x, y = np.cos(E)-e, np.sqrt(1-e*e)*np.sin(E)
    return 0.5*np.sum(x[:-1]*y[1:]-x[1:]*y[:-1])
a1, a2 = area(0), area(np.pi); check(f"2d 扇形の面積 {a1:.6f} = {a2:.6f} (= w√(1-e²)/2)", abs(a1-a2) < 1e-6 and abs(a1-w*0.8/2) < 1e-6)
# 3e: 回転行列は右手系の正回転で、順序により結果が異なる / {Lx,Ly}=Lz と同じ構造定数
h = np.pi/2; X, Y = A.rot("x", h), A.rot("y", h)
check("3e R_x(90°)y=z, R_y(90°)z=x", np.allclose(X@[0, 1, 0], [0, 0, 1]) and np.allclose(Y@[0, 0, 1], [1, 0, 0]))
check("3e R_yR_x ≠ R_xR_y", not np.allclose(Y@X, X@Y))
# 投影: 画面の右・上・手前が右手系をなす
c = A.Cam(35, 24); f = lambda v: np.array([*c(v)[:2], c.depth(v)])
check("投影が右手系", np.isclose(np.linalg.det(np.array([f(v) for v in np.eye(3)]).T), 1))
# 8c: Re Y_lm の節線は、|m| 本の経線 (大円) と l-|m| 本の緯線で計 l 本
good = True
for l in range(4):
    for m in range(-l, l+1):
        p = np.sign(np.round(sph_harm_y(l, m, np.linspace(1e-3, np.pi-1e-3, 5000), 0.0).real, 12)); p = p[p != 0]
        q = np.sign(sph_harm_y(l, m, 1.0, np.linspace(0, 2*np.pi, 5000)+0.01).real)
        good &= (p[1:] != p[:-1]).sum() + (q[1:] != q[:-1]).sum()/2 == l
check("8c 節線の総数 = l (l≤3)", good)
# 8d: 位相を進めると m>0 は φ の増加方向、m<0 は減少方向へ模様が動く
F = np.linspace(0, 2*np.pi, 3600, endpoint=False); good = True
for m in (-3, -2, -1, 1, 2, 3):
    s = lambda t: (sph_harm_y(3, m, 1.0, F)*np.exp(-1j*t)).real
    good &= np.allclose(s(0.3), np.interp((F-0.3/m) % (2*np.pi), F, s(0), period=2*np.pi), atol=1e-4)
check("8d 回転の向きは m の符号で決まる (角度 τ/m)", good)
# 8c: 球の画素→(θ,φ) の対応: 投影し直すと元の画素に戻る
S = np.stack([np.sin(B.TH)*np.cos(B.PHI), np.sin(B.TH)*np.sin(B.PHI), np.cos(B.TH)], -1)[B.INS]
u = S[:, 1]; v = -np.sin(B.EL)*S[:, 0]+np.cos(B.EL)*S[:, 2]
check("8c 画素と角度の対応", np.allclose(u, B.U[B.INS], atol=1e-9) and np.allclose(v, B.W[B.INS], atol=1e-9))
# 9: 円錐の半径 √(l(l+1)-m²)、下限
check("9c l(l+1)-m² ≥ l", all(l*(l+1)-m*m >= l for l in range(50) for m in range(-l, l+1)))
print(f"{sum(ok)}/{len(ok)} passed"); raise SystemExit(not all(ok))
