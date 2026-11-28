#!/bin/bash
# DDEM with a method-independent K = 25% of the clients (run_protocol.py --methods ddem25), the smaller of the two
# values of DDEM's own experiments, on every partition with a DDEM baseline: label skew (4 datasets x 3 seeds, also
# with private selection, eps1 in {4, 2, 1}), attribute skew (CelebA, FairFace) and natural clients (ACSIncome
# states, Sent140 groups). DDEM's selection does not depend on the encoder, so it runs once per partition, on the
# main encoder. Needs no other selection. -> results/<partition root>/<encoder>/g0.5_e<eps>_D128/ddem25/
source "$(dirname "$0")/common.sh"
P="$PY -u -m experiments.run_protocol"
M="--methods ddem25"
for s in $SEEDS; do
  for ds in $DATASETS; do
    $P $(part $ds $s) --encoders $(main_enc $ds) --eps inf 4 2 1 $M > logs/ddem25_${ds}_$s.log 2>&1 &
  done
  $P images --dataset celeba --max-samples 0 --num-clients 100 --partition-on attr --partition-seed $s --encoders clip-b32 \
      $M > logs/ddem25_celeba_attr_$s.log 2>&1 &
  $P images --dataset fairface --max-samples 80000 --num-clients 100 --partition-on attr --partition-seed $s --encoders clip-b32 \
      $M > logs/ddem25_fairface_attr_$s.log 2>&1 &
  $P tabular --task Sent140 --partition groups --encoders minilm --tab-root conv_results_tabular_sent140_groups \
      --partition-seed $s $M > logs/ddem25_sent_groups_$s.log 2>&1 &
  wait
done
$P tabular --task ACSIncome --partition states --encoders raw $M > logs/ddem25_acs_states.log 2>&1
echo "ALL DONE $(date)"
