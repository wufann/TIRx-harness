#!/bin/bash
# State of the unattended e2e runs (works on the login node; no job id needed).
# Usage: runs.sh [--all]    active runs (or the last 5), or every run with --all
exec python3 "$(dirname "$(readlink -f "$0")")/../e2e/e2e.py" status "$@"
