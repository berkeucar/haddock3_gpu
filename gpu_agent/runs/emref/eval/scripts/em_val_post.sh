#!/bin/bash
# Validate current-attempt outputs and stage both input tables before publication.
# em_val_post.sh VALIDATION_RUN_DIR [JOBS]
set -euo pipefail
here=$(CDPATH= cd -L -- "$(dirname -- "$0")" && pwd -L)
GA=$(CDPATH= cd -L -- "$here/../../../.." && pwd -L)
export PATH="$GA/env/bin:$PATH"
exec python3 -IB "$here/em_attempt.py" post "${1:?validation run dir}" "${2:-4}"
