#!/usr/bin/env bash
set -eu
tools=$(cd "$(dirname "$0")" && pwd)
python -u "$tools/prepare6.py" valid train real test fresh audit
python -u "$tools/home_cal.py"
