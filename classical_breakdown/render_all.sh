#!/bin/bash
# 全編を60分割し、4並列で描画する (OpenGL は CPU 上の llvmpipe)
cd "$(dirname "$0")"; mkdir -p build/chunks; export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 0 59 | xargs -P 4 -I{} bash -c 's=$(date +%s); python render.py chunk {} 60 build/chunks/$(printf %02d {}).mp4 && echo "{} ok $(( $(date +%s)-s ))s"'
