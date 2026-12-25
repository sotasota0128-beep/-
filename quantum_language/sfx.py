"""効果音を合成する (演出。録音素材は使わない)。風切り音の強さはカメラの速さ、打音の時刻は映像の出来事から決める。"""
import numpy as np
from scipy.signal import butter, sosfilt
import render as V
SR = 48000; N = int(V.END*V.FPS)*SR//V.FPS; g = np.random.default_rng(3); T = V.T
def band(x, a, b): return sosfilt(butter(2, [a, b], "band", fs=SR, output="sos"), x)
def make():
    ts = np.arange(0, V.END, 1/60); sp = np.zeros(len(ts))
    for i, t in enumerate(ts):
        s, o, _, _, c, _ = V.SHOTS[V.shot(t)]; a = max(t-1/60, s+1e-4); sp[i] = np.linalg.norm(np.subtract(c(t-o)[0], c(a-o)[0]))/max(t-a, 1e-3) if t-s > .02 else 0
    sp = np.convolve(np.clip(sp, 0, 26), np.hanning(15)/np.hanning(15).sum(), "same"); X = np.arange(N)/SR; v = np.interp(X, ts, sp)/18; n = g.normal(size=N)
    o = .18*band(n, 90, 500)*np.clip(v, 0, 1.4)+.08*band(n, 600, 3000)*np.clip(v, 0, 1.4)**2
    o += .014*(np.sin(2*np.pi*55*X)+.6*np.sin(2*np.pi*82.5*X+np.sin(2*np.pi*.07*X))+.3*np.sin(2*np.pi*110.3*X))*np.clip(X/2, 0, 1)*np.clip((V.END-X)/2, 0, 1)
    def hit(t, amp, f, dec, noise=.2):
        i = int(t*SR); m = min(int(SR*dec*6), N-i); u = np.arange(max(m, 0))/SR; o[i:i+len(u)] += amp*np.exp(-u/dec)*(np.sin(2*np.pi*(f*u+f*.10*(1-np.exp(-u/.03))))+noise*g.normal(size=len(u)))*np.clip(u/.002, 0, 1)
    for s in V.SHOTS[1:]: hit(s[0], .10, 70, .16, .12)
    P = (392, 523, 659)
    hit(T["b1"]+3.8, .3, 60, .3); [hit(T["b3"]+s, .12, 220*1.19**j, .12, .1) for j, (s, _) in enumerate(V.ST[1:])]; hit(T["c1"]+2.5, .3, 55, .3)
    for j in range(3): hit(T["c3"]+2.1+.9*j, .10, P[j], .18, .02); hit(T["e2"]+2.2+.6*j, .10, P[j], .18, .02)
    for t, l in zip(V.T5, V.L5): hit(T["e1"]+t, .09, P[l], .12, .05)
    for t, l in zip(V.T6[:220], V.L6): hit(T["f1"]+t, .05, P[l], .05, .1)
    for t, l in V.E3: hit(T["e3"]+t, .14, P[l], .30, .02)
    for t, _ in V.JP: hit(T["e3"]+t, .45, 48, .3)
    q = np.linspace(0, 7.4, 3000); z = np.array([V.Q8(a) for a in q])*8
    for k in range(1, 9): hit(T["h2"]+q[np.argmax(z >= k-1e-6)], .16, 262*2**((0, 2, 4, 5, 7, 9, 11, 12)[k-1]/12), .30, .02)
    hit(V.END-4.6, .35, 48, .5, .1); return o
