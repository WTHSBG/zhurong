#!/bin/bash
# Start the adaptive SGLang stress worker.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
INTENSITY="${1:-7}"
case "$INTENSITY" in
  [1-9]|10) ;;
  *) echo "强度必须是 1-10，例如：bash start.sh 7"; exit 2 ;;
esac

if [[ -f "$DIR/zhurong.pid" ]]; then
  PID="$(cat "$DIR/zhurong.pid" 2>/dev/null || true)"
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null &&
     ps -p "$PID" -o args= | grep -q '[z]hurong_worker.py'; then
    echo "ZhuRong 已在压测（pid=$PID），请先执行 bash stop.sh"
    exit 1
  fi
  rm -f "$DIR/zhurong.pid"
fi

rm -f "$DIR/stop.flag"
nohup python3 -u "$DIR/zhurong_worker.py" "$INTENSITY"   > "$DIR/zhurong.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$DIR/zhurong.pid"
sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  cat "$DIR/zhurong.log"
  exit 1
fi
echo "ZhuRong 动态压测已启动 max_intensity=$INTENSITY pid=$PID"
echo "真实负载出现时自动让路，连续空闲后逐级恢复"
echo "状态：$DIR/status.txt"
