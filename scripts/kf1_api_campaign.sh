#!/bin/bash
# Usage: kf1_api_campaign.sh <campaign-subcommand> [args...]   (e.g. api --root ... --model or-qwen)
#        kf1_api_campaign.sh multi "<campaign args 1>" "<campaign args 2>" ...   (run in order, one docker lifetime)
# Model calls go to OpenRouter, so no GPU and no vLLM: starts rootless docker, runs `python -m cah.campaign <args>`,
# then removes the containers and stops docker. Nothing is left running when the script ends (success, failure, kill).
set -u
BASE=${CAH_BASE:-/tmp/${USER}_cah}
TAG=$(date +%m%d_%H%M)_api_$1
LOG=$BASE/logs/campaign_$TAG.log
mkdir -p $BASE/logs
export HF_HOME=$BASE/hf XDG_CACHE_HOME=$BASE/xdg MSWEA_COST_TRACKING=ignore_errors MSWEA_SILENT_STARTUP=1 LITELLM_LOG=ERROR
[ -f ~/.cah_env ] || { echo "$(date +%T) NO_KEY_FILE" >> $LOG; exit 2; }
set -a; . ~/.cah_env; set +a
[ -n "${OPENROUTER_API_KEY:-}" ] || { echo "$(date +%T) NO_KEY" >> $LOG; exit 2; }
cleanup() {
  echo "$(date +%T) cleanup" >> $LOG
  # another campaign may share docker: then leave its containers and docker alone (ours stop themselves:
  # each instance removes its container, and a leftover one exits when its container timeout ends)
  if pgrep -u $USER -f "^bash [^ ]*prepull.sh" >/dev/null || pgrep -u $USER -f "^bash [^ ]*kf1_(api_)?campaign.sh" | grep -vq "^$$\$"; then
    echo "$(date +%T) docker kept running (another job uses it)" >> $LOG
  else
    docker ps -q | xargs -r docker rm -f >/dev/null 2>&1
    systemctl --user stop docker docker.socket 2>/dev/null
  fi
  echo "$(date +%T) CAMPAIGN_EXIT" >> $LOG
}
trap cleanup EXIT
trap "exit 1" INT TERM
systemctl --user start docker
for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
echo "$(date +%T) docker up" >> $LOG
cd ~/coding-agent/repo
if [ "$1" = multi ]; then
  shift
  for job in "$@"; do
    echo "$(date +%T) job: $job" >> $LOG
    # word-splitting of the job string is intended: each job is a plain argument list without quotes
    ~/coding-agent/venv/bin/python -m cah.campaign $job >> $LOG 2>&1
    echo "$(date +%T) job rc=$?" >> $LOG
  done
else
  ~/coding-agent/venv/bin/python -m cah.campaign "$@" >> $LOG 2>&1
  echo "$(date +%T) campaign rc=$?" >> $LOG
fi
