#!/usr/bin/env bash
# Run a training command on RunPod, restarting it if it dies. Use the same line
# on a single pod and on every pod of an Instant Cluster:
#
#   bash examples/launch/runpod.sh \
#       python -m examples.mnist.main --workdir=/workspace/runs/a
#
# One process per pod drives all of the pod's GPUs. On a cluster RunPod sets
# PRIMARY_ADDR, PRIMARY_PORT, NUM_NODES and NODE_RANK, which become the three
# flags that join the pods into one job. --workdir must be on the network volume.
#
# If one pod goes away, the others restart and wait for it to rejoin, 5 minutes
# per attempt, before they give up. MAX_RESTARTS (default 3) sets the attempts.
#
# An example to copy, not part of jaxlit. For another provider, change where the
# three flags come from.
set -uo pipefail

max_restarts="${MAX_RESTARTS:-3}"

flags=()
if [[ "${NUM_NODES:-1}" -gt 1 ]]; then
  # NUM_NODES, not WORLD_SIZE: that one counts GPUs.
  flags=(
    "--coordinator=${PRIMARY_ADDR:?}:${PRIMARY_PORT:?}"
    "--num_processes=${NUM_NODES}"
    "--process_id=${NODE_RANK:?}"
  )
  # The pods' private network; NCCL would otherwise try every interface.
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ens1}"
fi

# Pass a stop request on, so that the run saves its state, and do not restart.
child=""
stopping=0
stop() {
  stopping=1
  [[ -n "$child" ]] && kill -TERM "$child" 2>/dev/null
}
trap stop TERM INT

for ((attempt = 0; ; attempt++)); do
  "$@" ${flags[@]+"${flags[@]}"} &
  child=$!
  # A signal from before `child` was set had nobody to go to.
  [[ $stopping -eq 1 ]] && stop
  wait "$child"
  code=$?
  # A trapped signal ends `wait` early: wait again for the command itself.
  while kill -0 "$child" 2>/dev/null; do
    wait "$child"
    code=$?
  done
  if [[ $code -eq 0 || $stopping -eq 1 || $attempt -ge $max_restarts ]]; then
    exit "$code"
  fi
  echo "exit code $code; restart $((attempt + 1))/$max_restarts"
  sleep "${RESTART_DELAY:-5}"
  [[ $stopping -eq 1 ]] && exit "$code"
done
