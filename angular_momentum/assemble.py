"""各シーンを結合し、mp4 (音量正規化済み) と srt を作る。使い方: python assemble.py l|h 出力名"""
import json, re, subprocess, sys
from pathlib import Path
from script import SCRIPT
H = Path(__file__).parent; q, out = sys.argv[1], sys.argv[2]
SUB = {k: re.sub(r"<[^>]+>", "", s) for ls in SCRIPT.values() for k, s, _ in ls}
vids = [next((H/f"build/media_{q}/{s}").rglob(f"{s}.mp4")) for s in SCRIPT]
def dur(p): return float(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=duration", "-of", "csv=p=0", str(p)]))
fmt = lambda t: f"{int(t//3600):02}:{int(t%3600//60):02}:{int(t%60):02},{int(t%1*1000):03}"
t0, srt, chap, n = 0.0, [], [], 0
for s, v in zip(SCRIPT, vids):
    chap.append((s, t0))
    for k, a, b in json.loads((H/f"build/times/{s}.json").read_text())["log"]:
        n += 1; srt.append(f"{n}\n{fmt(t0+a)} --> {fmt(t0+b)}\n{SUB[k]}\n")
    t0 += dur(v)
(H/f"{out}.srt").write_text("\n".join(srt))
inp = [x for v in vids for x in ("-i", str(v))]
# 音声が映像より短いシーンは無音で埋めてから結合し、同期ずれの蓄積を防ぐ
fc = "".join(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,apad,atrim=0:{dur(v):.4f}[a{i}];" for i, v in enumerate(vids))
fc += "".join(f"[{i}:v][a{i}]" for i in range(len(vids))) + f"concat=n={len(vids)}:v=1:a=1[v][a0x];[a0x]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]"
subprocess.check_call(["ffmpeg", "-y", "-v", "error", *inp, "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "20",
                       "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(H/f"{out}.mp4")])
for s, t in chap: print(s, f"{int(t//60)}:{int(t%60):02}")
print("total", t0)
