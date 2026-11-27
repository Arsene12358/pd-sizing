#!/bin/bash
# Runs ON the jump host. One call of the prefill stress client with a request set (pstress_set.py) inside the container
# of NODE; the RESULT line goes to runs/RUN/sweep.log. usage: psb_run.sh RUN NODE TAG SETFILE <pstress_set.py arguments>
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; NODE=$2; TAG=$3; SETF=$4; shift 4
S=/root/toklin-glm53/stress; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; IP=$NET.$NODE
D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
scp -q -o BatchMode=yes $S/pstress_set.py $SETF root@$IP:$NS/ || { echo "pstress_set.py / set not copied" >> $D/sweep.log; exit 1; }
echo "CALL $TAG $(date '+%F %T') | $*" >> $D/sweep.log
$H root@$IP "docker exec toklin-dep python3 /work/stress/pstress_set.py --url http://127.0.0.1:30000 --key $KEY --prompts /work/prompts_266k.npy --set /work/stress/$(basename $SETF) --tag $TAG --outdir /work/out/$RUN $*" 2>&1 | grep -E "RESULT|flush_cache|Traceback|Error|rror:" >> $D/sweep.log
tail -n 1 $D/sweep.log | cut -c1-600
