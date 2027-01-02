#!/usr/bin/env bash
# Stage 2: everything that the local LLM has to do for its own checks. It needs the GPU.
#
#     bash tools/run_qwen_checks.sh
#
#     bash tools/run_qwen_checks.sh real    (the real cases, after `whyfail freeze-own`)
#
# It shows a live progress bar. Ctrl+C stops it. Start it again to go on: finished sessions and
# cases are skipped.
cd "$(dirname "$0")/.." || exit 1
exec .venv/Scripts/python tools/run_qwen_checks.py "$@"
