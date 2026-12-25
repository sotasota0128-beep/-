"""映像で使う物理。長さは描画用の単位 (実物の縮尺ではない)。"""
import numpy as np
# ---- 二重スリット: 進行方向 y, 横方向 x。スリット直後をガウス型とした近軸シュレーディンガー方程式の厳密解 ----
A, SIG, LAM, D = 1.0, .17, .28, 12.0      # スリット中心 ±A, 幅, ド・ブロイ波長, スクリーンまでの距離
K = 2*np.pi/LAM
def tau(y): return y/(2*K*SIG**2)
def psi1(x, y, a): z = 1+1j*tau(y); return np.exp(-(x-a)**2/(4*SIG**2*z))/np.sqrt(z)
def n1(x, y=D): return abs(psi1(x, y, -A))**2                     # 左だけ開けたとき届く数 (相対値)
def n2(x, y=D): return abs(psi1(x, y, A))**2
def n12(x, y=D): return abs(psi1(x, y, -A)+psi1(x, y, A))**2      # 両方開けたとき
FR = 2*np.pi*SIG**2*(1+tau(D)**2)/(tau(D)*A)                       # 縞の間隔 (遠方で λD/d)
XD = FR/2                                                          # 最初の暗い縞
# ---- シュテルン＝ゲルラッハ: B=(-βx, 0, B0+βz)。μz が保存し、力は一定 ----
L, S, ZMAX = 5.0, 14.0, 1.6                                        # 磁石の長さ, スクリーンの位置, μz=±μ のずれ
Q = ZMAX/(L*L/2+L*(S-L))
def defl(y, s, q=Q, l=L):                                          # s = μz/μ
    y = np.asarray(y, float); return q*s*np.where(y < 0, 0, np.where(y < l, y*y/2, l*l/2+l*(y-l)))
MUB, GRAD, LR, MAG, VAG = 9.274e-24, 1e3, .035, 107.87*1.6605e-27, 540.
ZREAL = MUB*GRAD*LR**2/(2*MAG*VAG**2)                              # 磁石の出口でのずれ [m]
def sample(pdf, x, n, rng): c = np.cumsum(pdf); return np.interp(rng.random(n)*c[-1], c, x)
