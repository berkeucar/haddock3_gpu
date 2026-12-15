#!/bin/bash
# stage0 try: platform check + reseed proof on one dev pair, run side by side.
# Written by an AI agent (stage0_baseline); not yet reviewed by a human.
#  A) emref_only with the ORIGINAL seeds (offset 0): must reproduce 05_emref
#     model by model if hpce705 behaves like the original machine.
#  B) flexref_short, first 10 seletop models, seeds +20000, debug=true: the
#     .inp files must carry seed+20000 and the models must differ.
set -uo pipefail
pair=$1
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/run_arm.sh" "$pair" emref_only 0 > "$H3GPU_RUN_DIR/A_emref.log" 2>&1 & pa=$!
bash "$here/run_arm.sh" "$pair" flexref_short 20000 10 > "$H3GPU_RUN_DIR/B_flexref.log" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
echo "A rc=$ra B rc=$rb"
exit $(( ra || rb ))
