#!/usr/bin/env bash
# Full experiment matrix. Two queues in parallel (4 threads each). Equal budget: TOK tokens per run.
set -e
cd "$(dirname "$0")/.."
TOK=${TOK:-6e6}
C="--tokens $TOK --batch 32 --block_size 128 --threads 4 --eval_every 200"
M="--moe 1 --n_experts 8 --top_k 2"
run() { python -m minillm.train $C "$@" && python -m minillm.evaluate --name "$2"; }

queue_a() {  # English: ladder + dense vs MoE
  run --name bigram  --kind bigram --lr 1e-2 --data tinystories
  run --name attn1   --kind attn   --data tinystories
  run --name en_dense        --data tinystories
  run --name en_moe          --data tinystories $M
  run --name en_moe_shared   --data tinystories $M --shared_expert 1
}
queue_b() {  # English: own router ideas + Ukrainian
  run --name en_moe_hetero        --data tinystories $M --hetero_experts 1
  run --name en_moe_cost          --data tinystories $M --hetero_experts 1 --router cost --cost_lambda 0.5
  run --name en_moe_shared_cost   --data tinystories $M --hetero_experts 1 --router cost --cost_lambda 0.5 --shared_expert 1
  run --name uk_dense             --data uk_wiki
  run --name uk_moe_shared_cost   --data uk_wiki $M --hetero_experts 1 --router cost --cost_lambda 0.5 --shared_expert 1
}
queue_a > runs_a.log 2>&1 &
queue_b > runs_b.log 2>&1 &
wait
