#!/bin/bash
# Usage: kf1_campaign.sh <campaign-subcommand> [args...]
# Starts rootless docker + vLLM (GPUs 0-3), runs `python -m cah.campaign <args>`, then stops vLLM and
# docker and exits. Nothing is left running when the script ends (success, failure or kill).
set -u
BASE=${CAH_BASE:-/tmp/${USER}_cah}
M=$BASE/hf/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct-FP8/snapshots/dcaee4d4dfc5ee71ad501f01f530e5652438fde0
TAG=$(date +%m%d_%H%M)_$1
LOG=$BASE/logs/campaign_$TAG.log
mkdir -p $BASE/logs
export HF_HOME=$BASE/hf VLLM_CACHE_ROOT=$BASE/vllm_cache XDG_CACHE_HOME=$BASE/xdg MSWEA_COST_TRACKING=ignore_errors
export MSWEA_SILENT_STARTUP=1 LITELLM_LOG=ERROR
cleanup() {
  echo "$(date +%T) cleanup" >> $LOG
  [ -n "${VP:-}" ] && kill $VP 2>/dev/null && sleep 10 && kill -9 $VP 2>/dev/null
  pkill -9 -u $USER -f "vllm serve $M" 2>/dev/null
  # only count real campaign processes (an ssh command line that merely mentions the script must not match);
  # if another campaign shares docker, leave its containers and docker alone
  if pgrep -u $USER -f "^bash [^ ]*prepull.sh" >/dev/null || pgrep -u $USER -f "^bash [^ ]*kf1_(api_)?campaign.sh" | grep -vq "^$$\$"; then
    echo "$(date +%T) docker kept running (another job uses it)" >> $LOG
  else
    docker ps -q | xargs -r docker rm -f >/dev/null 2>&1
    systemctl --user stop docker docker.socket 2>/dev/null
  fi
  echo "$(date +%T) CAMPAIGN_EXIT" >> $LOG
}
# Refuse to start if someone (including another job of ours) already holds memory on GPUs 0-3.
BUSY=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i 0,1,2,3 | awk -F', ' '$2 > 2000 {print $1}' | tr '\n' ' ')
if [ -n "$BUSY" ]; then
  echo "$(date +%T) GPUS_BUSY: GPUs $BUSY already in use; not starting" >> $LOG
  exit 2
fi
trap cleanup EXIT
trap "exit 1" INT TERM
systemctl --user start docker
for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
CUDA_VISIBLE_DEVICES=0,1,2,3 ~/miniconda3/envs/sdhe/bin/vllm serve $M --served-model-name qwen3-coder \
  --tensor-parallel-size 4 --enable-expert-parallel --max-model-len 65536 --gpu-memory-utilization 0.80 --max-num-seqs 64 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --port 8011 \
  > $BASE/logs/vllm_$TAG.log 2>&1 &
VP=$!
for i in $(seq 1 180); do
  curl -s localhost:8011/health >/dev/null && break
  kill -0 $VP 2>/dev/null || { echo "VLLM_DIED" >> $LOG; exit 1; }
  sleep 5
done
echo "$(date +%T) vllm up" >> $LOG
cd ~/coding-agent/repo && ~/coding-agent/venv/bin/python -m cah.campaign "$@" >> $LOG 2>&1
echo "$(date +%T) campaign rc=$?" >> $LOG
