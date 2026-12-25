"""三つの箱を行き来する電子。成分は箱 1, 2, 3 の係数、エネルギーの単位は E0。"""
import numpy as np
HM = np.array([[1, -.5, 0], [-.5, 1, -.5], [0, -.5, 1]])                                   # エネルギーの演算子 (隣の箱へ移る項が -1/2)
EN = np.array([1-2**-.5, 1, 1+2**-.5])                                                      # 固有値
VN = np.array([[.5, 2**-.5, .5], [2**-.5, 0, -2**-.5], [.5, -2**-.5, .5]])                  # 固有ベクトル (行)
PSI, PHI, B1 = np.array([2, 2, 1])/3, np.array([2, 1, 2])/3, np.array([1., 0, 0])           # 例に使う状態。<PHI|PSI> = 8/9
CN = VN@B1; PN = CN**2                                                                      # 箱1の状態の係数と確率 1/4, 1/2, 1/4
MEAN, SD = float(PN@EN), float(np.sqrt(PN@EN**2-(PN@EN)**2))                                # 1 と 1/2
def mean(v): return float(v@HM@v)
def sd(v): return float(np.linalg.norm(HM@v-mean(v)*v))                                     # |H psi - <H> psi|
def wave(x): return (np.sin(np.pi*x)+.75*np.sin(2*np.pi*x)-.55*np.sin(5*np.pi*x))*np.sqrt(2/(1+.75**2+.55**2))   # 0<x<1 で規格化
