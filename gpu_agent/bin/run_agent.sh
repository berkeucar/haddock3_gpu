#!/bin/bash
# One supervised Codex session. Never start a model on an implicit invocation.
set -euo pipefail
umask 077
here=$(CDPATH= cd -L -- "$(dirname -- "$0")" && pwd -L)
exec python3 -IB "$here/codex_driver.py" "$@"
