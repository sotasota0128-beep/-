"""台本を VOICEVOX CORE で音声化し、build/audio/*.wav と build/durations.json を作る。

環境変数: VV_ORT (libvoicevox_onnxruntime.so), VV_DICT (Open JTalk 辞書), VV_VVM (4.vvm)
"""
import json, os, sys, wave
from pathlib import Path
from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, UserDict, VoiceModelFile
from voicevox_core import UserDictWord

# 別の動画の台本を読む場合は SCRIPT_DIR でそのディレクトリを指定する
ROOT = Path(os.environ.get("SCRIPT_DIR", Path(__file__).parent)).resolve()
sys.path.insert(0, str(ROOT))
from script import SCRIPT

STYLE_ID = 11  # 玄野武宏 (ノーマル)
OUT = ROOT / "build" / "audio"
OUT.mkdir(parents=True, exist_ok=True)

ort = Onnxruntime.load_once(filename=os.environ["VV_ORT"])
# 専門用語の読み: (表記, 読み, アクセント核)
WORDS = [
    ("ナブラ", "ナブラ", 1), ("生成子", "セイセイシ", 3), ("半整数", "ハンセイスウ", 5),
    ("ポアソン括弧", "ポアソンカッコ", 6), ("正準交換関係", "セイジュンコウカンカンケイ", 9),
    ("軌道角運動量", "キドウカクウンドウリョウ", 9), ("軌道角運動量演算子", "キドウカクウンドウリョウエンザンシ", 14),
    ("昇降演算子", "ショウコウエンザンシ", 7), ("固有値方程式", "コユウチホウテイシキ", 8),
    ("プサイ", "プサイ", 1), ("ラムダ", "ラムダ", 1), ("ド・ブロイ", "ドブロイ", 2), ("サインシータ", "サインシータ", 4),
]
jt = OpenJtalk(os.environ["VV_DICT"])
ud = UserDict()
for surface, yomi, acc in WORDS:
    ud.add_word(UserDictWord(surface, yomi, acc, priority=9))
jt.use_user_dict(ud)
syn = Synthesizer(ort, jt, cpu_num_threads=4)
with VoiceModelFile.open(os.environ["VV_VVM"]) as m:
    syn.load_voice_model(m)

dur, only = {}, set(sys.argv[1:])
djson = OUT.parent / "durations.json"
if only and djson.exists():
    dur = json.loads(djson.read_text())
for lines in SCRIPT.values():
    for key, _, speech in lines:
        if only and key not in only:
            continue
        q = syn.create_audio_query(speech, STYLE_ID)
        q.speed_scale, q.pre_phoneme_length, q.post_phoneme_length = 1.06, 0.1, 0.1
        p = OUT / f"{key}.wav"
        p.write_bytes(syn.synthesis(q, STYLE_ID))
        with wave.open(str(p)) as w:
            dur[key] = w.getnframes() / w.getframerate()
        print(f"{key} {dur[key]:.1f}s {q.kana}")
djson.write_text(json.dumps(dur, indent=1))
print("total", sum(dur.values()))
