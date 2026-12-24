# 角運動量 ― 古典論の定義から量子論の軌道角運動量へ

- `angular_momentum.mp4` : 解説動画 (1080p, 日本語ナレーション・字幕入り)
- `angular_momentum.srt` : 字幕ファイル

| ファイル | 役割 |
|---|---|
| `script.py` | 台本 (字幕と読み上げ文) |
| `tts.py` | VOICEVOX CORE による音声合成 |
| `common.py`, `scenes_a.py`, `scenes_b.py` | Manim による映像 |
| `render.sh`, `assemble.py` | 描画と結合 |
| `verify_formulas.py`, `verify_figures.py` | 数式・図の検証 |

## 再生成

必要なもの: Manim Community 0.22, SciPy, LaTeX, dvisvgm, Noto Sans CJK JP, FFmpeg、
VOICEVOX CORE 0.17.1 (voicevox_onnxruntime 1.23.2, 音声モデル `4.vvm`)、Open JTalk 辞書。

```bash
export VV_ORT=.../libvoicevox_onnxruntime.so VV_DICT=.../naist-jdic VV_VVM=.../4.vvm
python tts.py                          # 音声と build/durations.json
python verify_formulas.py && python verify_figures.py
./render.sh h                          # l にすると低解像度の確認用
python assemble.py h angular_momentum
```

## 前提と適用範囲

- 非相対論的な1粒子、直交座標での正準量子化。スピン、角運動量の合成、磁場中の運動は扱わない。
- m が整数であることは、位置の関数としての波動関数の一価性から導いている。
- 6c の図は実部 Re e^{imφ}、8c・8d の図は各球面上の最大値で規格化した Re Y_lm (Condon–Shortley の位相)。

## クレジット

音声: VOICEVOX:玄野武宏 (動画を利用・再配布する場合もこの表記が必要)。映像: Manim Community。
