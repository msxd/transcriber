#!/usr/bin/env bash
set -euo pipefail
umask 077
command -v python3 >/dev/null || { echo "Установите python3" >&2; exit 1; }
exec nice -n 10 python3 -X utf8 -u "$(dirname -- "$0")/transcribe.py" "$@"
