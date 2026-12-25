"""効果音を合成する。風切り音の強さはカメラの速さ、着弾音の時刻は映像の着弾時刻から決める (録音素材は使わない)。"""
import numpy as np
from scipy.signal import butter, sosfilt
import render as V
SR = 48000; N = int(V.END*V.FPS)*SR//V.FPS; g = np.random.default_rng(3)
def band(x, a, b): return sosfilt(butter(2, [a, b], "band", fs=SR, output="sos"), x)
def make():
    ts = np.arange(0, V.END, 1/60); sp = np.zeros(len(ts))
    for i, t in enumerate(ts): s, _, c, _ = V.SHOTS[V.shot(t)]; a = max(t-1/60, s+1e-4); sp[i] = np.linalg.norm(np.subtract(c(t)[0], c(a)[0]))/max(t-a, 1e-3) if t-s > .02 else 0
    sp = np.convolve(np.clip(sp, 0, 30), np.hanning(15)/np.hanning(15).sum(), "same"); T = np.arange(N)/SR; v = np.interp(T, ts, sp)/20; n = g.normal(size=N)
    o = .20*band(n, 90, 500)*np.clip(v, 0, 1.4)+.10*band(n, 600, 3000)*np.clip(v, 0, 1.4)**2
    o += .016*(np.sin(2*np.pi*55*T)+.6*np.sin(2*np.pi*82.5*T+np.sin(2*np.pi*.07*T))+.3*np.sin(2*np.pi*110.3*T))*np.clip(T/2, 0, 1)*np.clip((V.END-T)/2, 0, 1)
    def hit(t, amp, f, dec, noise=.3):
        i = int(t*SR); m = min(int(SR*dec*6), N-i); u = np.arange(max(m, 0))/SR; o[i:i+len(u)] += amp*np.exp(-u/dec)*(np.sin(2*np.pi*(f*u+f*.12*(1-np.exp(-u/.03))))+noise*g.normal(size=len(u)))*np.clip(u/.002, 0, 1)
    for t in V.Q_T[:160]: hit(t, .10, 1500*g.uniform(.8, 1.3), .02)
    for t in V.C_T[::12]: hit(t, .03, 900*g.uniform(.8, 1.3), .015)
    for s in V.SHOTS[1:]: hit(s[0], .12, 70, .16, .15)
    hit(V.IM, .5, 48, .30, .25); hit(V.C4, .5, 44, .4, .25); hit(V.B5+1.4, .3, 55, .3, .1); hit(V.END-4.3, .35, 48, .5, .1)
    return o
