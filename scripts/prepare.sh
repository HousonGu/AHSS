#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
workers=${JOBS:-4}
case "$workers" in 1|2|3|4) ;; *) echo 'JOBS must be 1 to 4' >&2; exit 2;; esac
printf '%s\n' favorita m5 rossmann rohlik | xargs -n 1 -P "$workers" bash -ec '
    echo "Starting $1"
    "${PYTHON:-python}" scripts/download.py "$1"
    "${PYTHON:-python}" scripts/clean.py "$1"
    echo "Finished $1"
' _
