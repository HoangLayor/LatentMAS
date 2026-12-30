#!/bin/bash
# Queue for the proposed-method study (see PROPOSAL_PREREG_VI.md). One GPU process at a time (4 GB card). Every stage is resumable: re-run the
# script after an interruption and finished questions are skipped.  Order = value / cost:  G1 (H0,H1) -> E5 (probes) -> H5 (asym) -> G2 (H2,H3) -> G3 (end-to-end).
#   SKIP="g1 e5" bash ... skips finished stages (keeps their logs).
#   usage: bash kv_relay/run_proposal.sh [G1_N] [G2_N] [G3_N] [E5_N] [H5_N]
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUTF8=1
[ -z "$HF_HOME" ] && [ -d "D:/Projects/a2i2/.latentmas_test/hf" ] && export HF_HOME=D:/Projects/a2i2/.latentmas_test/hf
PY=${PY:-python}
[ -x "D:/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe" ] && PY=D:/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe
G1_N=${1:-48}; G2_N=${2:-30}; G3_N=${3:-40}; E5_N=${4:-300}; H5_N=${5:-80}
O=runs/prop
mkdir -p $O
stage() { # name, command...
  local name=$1; shift
  case " $SKIP " in *" $name "*) echo "[$(date +%H:%M:%S)] skip  $name" | tee -a $O/queue.log; return;; esac
  echo "[$(date +%H:%M:%S)] start $name" | tee -a $O/queue.log
  "$@" > $O/$name.log 2>&1
  echo "[$(date +%H:%M:%S)] end   $name rc=$?" | tee -a $O/queue.log
}
stage g1 $PY prop_gsm_mech.py --n $G1_N --out $O/g1_gsm_mech
stage e5 $PY prop_e5_probe.py --n $E5_N --out $O/e5_probe
stage h5 $PY prop_h5_asym.py --n $H5_N --out $O/h5_asym
stage g2 $PY prop_gsm_h2.py --n $G2_N --out $O/g2_gsm_h2
stage g3 $PY prop_gsm_e2e.py --n $G3_N --g1 $O/g1_gsm_mech/records.jsonl --out $O/g3_gsm_e2e
$PY prop_stats.py --root $O > $O/stats.log 2>&1
echo "[$(date +%H:%M:%S)] ALL DONE" | tee -a $O/queue.log
