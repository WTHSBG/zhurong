#!/bin/bash
# Stop the adaptive SGLang stress worker.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PID="$(cat "$DIR/zhurong.pid" 2>/dev/null || true)"

if [[ -z "$PID" ]] || ! kill -0 "$PID" 2>/dev/null; then
  rm -f "$DIR/zhurong.pid" "$DIR/state.json" "$DIR/stop.flag"
  printf '未压测 stopped_at=%s\n' "$(date '+%F %T')" > "$DIR/status.txt"
  echo "ZhuRong 当前未压测"
  exit 0
fi

if ! ps -p "$PID" -o args= | grep -q '[z]hurong_worker.py'; then
  echo "pid=$PID 不是 zhurong_worker.py，仅清理状态文件"
  rm -f "$DIR/zhurong.pid" "$DIR/state.json" "$DIR/stop.flag"
  exit 1
fi

touch "$DIR/stop.flag"
kill -TERM "$PID" 2>/dev/null || true
for _ in $(seq 1 15); do
  kill -0 "$PID" 2>/dev/null || break
  sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
  kill -KILL "$PID" 2>/dev/null || true
fi
rm -f "$DIR/zhurong.pid" "$DIR/state.json" "$DIR/stop.flag"
printf '未压测 stopped_at=%s\n' "$(date '+%F %T')" > "$DIR/status.txt"
echo "ZhuRong 压测已停止"
