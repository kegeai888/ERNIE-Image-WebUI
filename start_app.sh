#!/usr/bin/env bash
set -euo pipefail

PORT=7860
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

get_port_pids() {
  lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null | sort -u
}

terminate_pids() {
  local signal="$1"
  shift

  if [ "$#" -eq 0 ]; then
    return 0
  fi

  kill "-${signal}" "$@" 2>/dev/null || true
}

mapfile -t pids < <(get_port_pids)
if [ "${#pids[@]}" -gt 0 ]; then
  terminate_pids TERM "${pids[@]}"

  for _ in {1..20}; do
    if ! get_port_pids >/dev/null || [ -z "$(get_port_pids)" ]; then
      break
    fi
    sleep 0.2
  done

  mapfile -t remaining_pids < <(get_port_pids)
  if [ "${#remaining_pids[@]}" -gt 0 ]; then
    terminate_pids KILL "${remaining_pids[@]}"

    for _ in {1..20}; do
      if ! get_port_pids >/dev/null || [ -z "$(get_port_pids)" ]; then
        break
      fi
      sleep 0.2
    done
  fi
fi

if [ -n "$(get_port_pids)" ]; then
  echo "端口 ${PORT} 仍被占用，启动终止。" >&2
  exit 1
fi

sleep 2
exec python "${ROOT_DIR}/app.py"
