#!/usr/bin/env bash
# Kept so existing commands keep working; see download_models.py (which also runs on Windows).
exec python3 "$(cd "$(dirname "$0")" && pwd)/download_models.py" "$@"
