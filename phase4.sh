# Phase 4: GPU 0 scores seeds 0 and 2, GPU 1 scores seed 1. Then the comparison table.
( CUDA_VISIBLE_DEVICES=0 python -m eval.v2_test run 0 >> v2_seed0.log 2>&1; echo "seed 0 finished, exit code $?"
  CUDA_VISIBLE_DEVICES=0 python -m eval.v2_test run 2 >> v2_seed2.log 2>&1; echo "seed 2 finished, exit code $?" ) &
( CUDA_VISIBLE_DEVICES=1 python -m eval.v2_test run 1 >> v2_seed1.log 2>&1; echo "seed 1 finished, exit code $?" ) &

seconds=0
while [ -n "$(jobs -r)" ]; do
  sleep 60; seconds=$((seconds+60))
  [ $((seconds % 300)) -ne 0 ] && continue
  date
  for i in 0 1 2; do
    [ -f v2_seed$i.log ] && echo "seed $i | $(grep -E '^\[(v2|eval|data)\]|Error' v2_seed$i.log | tail -n 1 | cut -c1-100)"
  done
done
wait
python -m eval.v2_test table && echo "PHASE 4 DONE"
