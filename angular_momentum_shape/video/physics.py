"""波動関数の各因子。r は a0 単位。どちらも内側 (北極側) で正則な解で、量子数が半端でも方程式の解になっている。"""
import numpy as np
from scipy.special import hyp1f1
def hyp2f1(a, b, c, z):
    """級数の和。scipy 版は c-a-b が負の整数だと z→1 の近くで値を返さないことがある。
    打ち切りのため、量子数が半端なときに使えるのは南極から 0.025 rad まで (そこでの誤差は約 4%)。"""
    t = np.ones_like(z); s = t.copy()
    for k in range(20000):
        t = t*(a+k)*(b+k)/((c+k)*(k+1))*z; s += t
        if k > 8 and np.all(abs(t) < 1e-12*(1+abs(s))): break
    return s
def R(r, n, l): return r**l*np.exp(-r/n)*hyp1f1(l+1-n, 2*l+2, 2*r/n)
def Th(t, l, m): a = abs(m); return np.sin(t)**a*hyp2f1(a-l, a+l+1, a+1, (1-np.cos(t))/2)
def turn(n, l): d = n*np.sqrt(n*n-l*(l+1)); return n*n-d, n*n+d        # E = Veff となる距離
def box(n, l): return turn(n, l)[1]+4*n                                # 3D表示の枠の半径
def Veff(r, l): return l*(l+1)/2/r**2-1/r                              # 単位: ハートリー
def coR(n, l):
    c = [1.]
    for k in range(n-l-1): c.append(c[k]*(l+1-n+k)/(2*l+2+k)/(k+1))
    return c
def coT(l, m):
    a = abs(m); c = [1.]
    for k in range(l-a): c.append(c[k]*(a-l+k)*(a+l+1+k)/(a+1+k)/(k+1))
    return c
