# Phase 3B. GPU 0: the TRL comparison. GPU 1: two more reference runs, so the reference also has three seeds.
python - <<'PY' || { echo "HF token problem: attach the HF_TOKEN secret, then run again"; exit 1; }
from grpo.backup import Backup
Backup("grpo-v2-backup", "phase3b_check")
PY

ref () {  # name seed
  saved=$(python -c "from grpo.backup import _token; from huggingface_hub import HfApi; a=HfApi(token=_token()); print(a.file_exists(a.whoami()['name']+'/grpo-v2-backup', '$1/ckpt/state.pt'))")
  resume=""; [ "$saved" = "True" ] && resume="--resume"
  CUDA_VISIBLE_DEVICES=1 python -m grpo.train --run-name $1 --seed $2 --steps 300 --lr 5e-5 --val-every 50 \
    --hub grpo-v2-backup $resume >> $1.log 2>&1
  echo "$1 finished, exit code $?"
}

( CUDA_VISIBLE_DEVICES=0 python trl_compare.py --run-name trl_ref --hub grpo-v2-backup >> trl_ref.log 2>&1
  echo "trl_ref finished, exit code $?" ) &
( ref main_lr5e5_seed1 1
  ref main_lr5e5_seed2 2 ) &

seconds=0
while [ -n "$(jobs -r)" ]; do
  sleep 60; seconds=$((seconds+60))
  [ $((seconds % 600)) -ne 0 ] && continue
  date
  for n in trl_ref main_lr5e5_seed1 main_lr5e5_seed2; do
    [ -f $n.log ] && echo "$n | $(grep '^step' $n.log | tail -n 1 | cut -c1-40) | $(grep -o 'VAL step [0-9]*: accuracy [0-9.]*' $n.log | tail -n 1)"
  done
done
wait
echo "PHASE 3B DONE"
