#!/bin/bash
# 使い方: ./render.sh l|h [シーン名...]   (l=480p15 確認用, h=1080p30 本番)。各シーンを最大4並列で描画する。
cd "$(dirname "$0")"; q=$1; shift
scenes=${@:-S00 S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11}
[ "$q" = h ] && opt="-r 1920,1080 --fps 30" || opt="-r 854,480 --fps 15"
mkdir -p build/logs
printf '%s\n' $scenes | xargs -P 4 -I{} bash -c '
 f=scenes_a.py; [[ {} > S04 ]] && f=scenes_b.py
 s=$(date +%s); OMP_NUM_THREADS=1 manim '"$opt"' --disable_caching --progress_bar none --media_dir build/media_'$q'/{} -o {}.mp4 $f {} > build/logs/{}.log 2>&1 && r=ok || r=FAIL
 echo "{} $r $(( $(date +%s)-s ))s"; grep -h OVERRUN build/logs/{}.log; [ "$r" = ok ]'
