"""描画済みの断片とナレーションを結合し、mp4 と srt を作る。"""
import re, subprocess
from pathlib import Path
import numpy as np, wave
from render import T, DUR, SUBS, END, FPS
H = Path(__file__).parent; B = H/"build"; SR = 48000
A = np.zeros(int(END*SR)+SR, "f4")
for k, t in T.items():
    w = wave.open(str(B/f"audio/{k}.wav")); r = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("f4")/32768
    x = x.reshape(-1, w.getnchannels()).mean(1); y = np.interp(np.arange(int(len(x)*SR/r))*r/SR, np.arange(len(x)), x); i = int(t*SR); A[i:i+len(y)] += y
A = A[:int(END*FPS)*SR//FPS]
import sfx
E = np.convolve(np.abs(A[::48]), np.hanning(400)/np.hanning(400).sum(), "same"); duck = 1-.72*np.clip(np.interp(np.arange(len(A)), np.arange(len(E))*48, E)/.02, 0, 1)   # 語りの間は効果音を下げる
FX = (sfx.make()*duck)[:len(A)].astype("f4"); on = duck < .5; print(f"語りの間: 声と効果音の差 {20*np.log10(np.sqrt((A[on]**2).mean())/np.sqrt((FX[on]**2).mean())):.1f} dB")
A = A+FX
with wave.open(str(B/"narration.wav"), "wb") as w: w.setparams((1, 2, SR, 0, "NONE", "")); w.writeframes((np.clip(A, -1, 1)*32767).astype("<i2").tobytes())
(B/"list.txt").write_text("".join(f"file '{p}'\n" for p in sorted((B/"chunks").glob("*.mp4"))))
f = lambda t: f"{int(t//3600):02}:{int(t%3600//60):02}:{int(t%60):02},{int(t%1*1000):03}"
(H/"classical_breakdown.srt").write_text("\n".join(f"{i+1}\n{f(t)} --> {f(t+DUR[k])}\n{SUBS[k]}\n" for i, (k, t) in enumerate(T.items())))
subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(B/"list.txt"), "-i", str(B/"narration.wav"), "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-maxrate", "6M", "-bufsize", "12M", "-pix_fmt", "yuv420p",   # GitHub の上限 100 MB に収める
                      
                       "-af", "loudnorm=I=-16:TP=-2:LRA=11,aresample=48000", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(H/"classical_breakdown.mp4")])
print(END, {k: round(v, 1) for k, v in T.items()})
