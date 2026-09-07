#!/usr/bin/env bash
# Kill any runaway process before the kernel OOM killer takes down the VM.
#
# Why this exists: under WSL2 a CUDA over-allocation does NOT fail. WDDM backs
# it with system memory, so a torch process quietly grows past VRAM into host
# RAM until the global OOM killer fires -- and on WSL that usually means the
# whole VM restarts, losing every background job. Measured 2026-08-04: two
# kills, both a single python at 30.3 GB anon-rss on a 30 GB WSL, from a
# diagnostic that asked for pop 1024 x 1920 points x 256 quadrature nodes.
#
# The real fix is --gpu-mem-frac (torch then raises a normal Python OOM). This
# is the backstop for anything that forgets.
#
#   usage: ram_watchdog.sh [max_rss_gb] [poll_seconds]
#     e.g. nohup tools/ram_watchdog.sh 12 20 >> runs/ram_watchdog.log 2>&1 &
#
# Only ever kills processes owned by the current user whose command line looks
# like our own compute (python), and never touches PID 1 or the agent itself.
set -u
MAXGB=${1:-12}
POLL=${2:-20}
MAXKB=$((MAXGB * 1024 * 1024))
SELF=$$

echo "[$(date -Is)] ram_watchdog: killing user python over ${MAXGB} GB RSS, polling ${POLL}s"
while true; do
  while read -r rss pid comm; do
    [ "$pid" = "$SELF" ] && continue
    case "$comm" in
      python|python3) ;;
      *) continue ;;
    esac
    if [ "$rss" -gt "$MAXKB" ]; then
      echo "[$(date -Is)] KILL pid=$pid comm=$comm rss=$((rss / 1024 / 1024))GB (limit ${MAXGB}GB)"
      ps -o pid,args -p "$pid" --no-headers 2>/dev/null | cut -c1-200
      kill -9 "$pid" 2>/dev/null
    fi
  done < <(ps -u "$(id -u)" -o rss=,pid=,comm= --sort=-rss 2>/dev/null | head -20)
  sleep "$POLL"
done
