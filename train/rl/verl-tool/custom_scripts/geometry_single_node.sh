set -euo pipefail
if [[ "${TRACE_SHELL:-0}" == "1" ]]; then
    set -x
fi

# ==========================================
# 1. Environment and hardware
# ==========================================
export WANDB_MODE="offline"
export NCCL_DEBUG=WARN
export VLLM_USE_V1=1
export PYTHONUNBUFFERED=1

# Prevent local worker traffic from being routed through a proxy if needed.
# export no_proxy=localhost,127.0.0.1,0.0.0.0,::1,$no_proxy

n_gpus_per_node=8
n_nodes=1

export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n_gpus_per_node - 1))) # Derived from n_gpus_per_node.

# ==========================================
# 2. Paths and model
# ==========================================
train_data_path="${RL_TRAIN_DATA:-$(pwd)/data/data_rl/multimodal/TutorGeo_interleaved_6k_train.parquet}"
val_data="${RL_VAL_DATA:-$(pwd)/data/data_rl/multimodal/TutorGeo_interleaved_val.parquet}"

if [[ ! -f "$train_data_path" ]]; then
    echo "Missing RL training data: $train_data_path" >&2
    echo "Set RL_TRAIN_DATA to the paper's 6K interleaved multimodal parquet file." >&2
    exit 1
fi
if [[ ! -f "$val_data" ]]; then
    echo "Missing RL validation data: $val_data" >&2
    echo "Set RL_VAL_DATA to the validation parquet file." >&2
    exit 1
fi

expected_train_samples="${RL_EXPECTED_TRAIN_SAMPLES:-6000}"
if [[ "$expected_train_samples" -gt 0 ]]; then
    actual_train_samples="$(
        python3 -c 'import sys; import pyarrow.parquet as pq; print(pq.ParquetFile(sys.argv[1]).metadata.num_rows)' "$train_data_path"
    )"
    if [[ "$actual_train_samples" -ne "$expected_train_samples" ]]; then
        echo "RL training data has $actual_train_samples rows; expected $expected_train_samples." >&2
        echo "Set RL_EXPECTED_TRAIN_SAMPLES=0 only when intentionally running a different experiment." >&2
        exit 1
    fi
fi
train_data="[$train_data_path]"

model_path="${SFT_MODEL_PATH:-$(pwd)/checkpoints/sft-reasoner}" # Do not append a trailing slash.
model_pretty_name=$(echo $model_path | tr '/' '_' | tr '[:upper:]' '[:lower:]')

# ==========================================
# 3. RL algorithm and hyperparameters
# ==========================================
rl_alg=grpo                # gae(ppo) or grpo
n=16                       # GRPO group size
batch_size=128             # Number of samples in each global training step
ppo_mini_batch_size=32
ppo_micro_batch_size_per_gpu=2
log_prob_micro_batch_size_per_gpu=2

lr=1e-6
kl_coef=0
kl_loss_coef=0.0
kl_loss_type=low_var_kl
entropy_coeff=0
reward_manager=math #

# ==========================================
# 4. Generation and rollout
# ==========================================
max_prompt_length=8192     # Maximum prompt length
max_response_length=16384 # Maximum generated length, excluding the prompt
max_token_len=$((max_prompt_length + max_response_length)) # Per-GPU token budget for actor, rollout, and reference log probabilities
temperature=1.0
top_p=1.0
rollout_mode='async'

enforce_eager=True
max_num_seqs=256 # Keep close to the global trajectory concurrency limit.
max_num_batched_tokens=16384 # vLLM token budget per scheduling batch.

# ==========================================
# 5. Distributed execution and memory
# ==========================================
strategy="fsdp"
fsdp_size=-1
tensor_model_parallel_size=1 # Number of GPUs used for tensor parallelism per request
ulysses_sequence_parallel_size=1
gpu_memory_utilization=0.6 # Lower this value if rollout workers run out of memory.
do_offload=True            # Offload parameters and optimizer state to CPU.
use_dynamic_bsz=True       # Dynamically batch examples by token count.

# ==========================================
# 6. Agent and tool server
# ==========================================
enable_agent=True          # Enable tool use.
tool_type=geometry_toolbox # Tool type registered by the server
max_turns=10               # Maximum visual-sketching iterations reported in the paper
max_obs_length=4096        # Maximum textual observation length; images are excluded.
max_action_length=4096     # Per-action limit; the full response remains capped above.
action_stop_tokens='</tool_call>' # Stop generation and execute the tool at this token.
mask_observations=True
enable_mtrl=True # Enable multi-turn reinforcement learning.
additional_eos_token_ids=[151645]

max_concurrent_trajectories=128 # Global limit for concurrent agent trajectories

# ==========================================
# 7. Run name and logging
# ==========================================
wandb_project=geometry
run_name_postfix="rl"

if [ "$enable_agent" = "True" ]; then
    run_name="${reward_manager}-${strategy}-agent-${model_pretty_name}-${rl_alg}-n${n}-b${batch_size}-lr${lr}-${run_name_postfix}-$(date +%Y%m%d_%H%M%S)"
else
    run_name="${reward_manager}-${strategy}-${model_pretty_name}-${rl_alg}-n${n}-b${batch_size}-lr${lr}-${run_name_postfix}-$(date +%Y%m%d_%H%M%S)"
fi
export VERL_RUN_ID=$run_name

# ==========================================
# 8. Start the tool server
# ==========================================
# Store stop tokens in the file format expected by verl-tool.
action_stop_tokens_file="$(mktemp)"
printf '%s' "$action_stop_tokens" > "$action_stop_tokens_file"

# Select a host address and an available port range.
host=$(hostname -i | awk '{print $1}')
port=$(shuf -i 40000-50000 -n 1)
tool_server_url=http://$host:$port/get_observation

mkdir -p logs
python -m verl_tool.servers.serve \
    --host $host --port $port \
    --tool_type $tool_type \
    --workers_per_tool 32 \
    --use_ray=True > logs/tool_server.log &
server_pid=$!

cleanup() {
    if kill -0 "$server_pid" 2>/dev/null; then
        pkill -P -9 "$server_pid" 2>/dev/null || true
        kill -9 "$server_pid" 2>/dev/null || true
    fi
    rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT INT TERM

echo "Server (pid=$server_pid) started at $tool_server_url"

# ==========================================
# 9. Start training
# ==========================================
# Stream training logs without Python output buffering.
PYTHONUNBUFFERED=1 python3 -m verl_tool.trainer.main_ppo \
    algorithm.adv_estimator=$rl_alg \
    data.train_files=$train_data \
    data.val_files=$val_data \
    data.train_batch_size=$batch_size \
    data.val_batch_size=256 \
    data.dataloader_num_workers=4 \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=16 \
    data.truncation='error' \
    reward_model.reward_manager=$reward_manager \
    reward_model.launch_reward_fn_async=True \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model'] \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$max_token_len \
    actor_rollout_ref.actor.use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.strategy=$strategy \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.kl_loss_type=$kl_loss_type \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coeff \
    actor_rollout_ref.actor.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$fsdp_size \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    actor_rollout_ref.agent.enable_agent=$enable_agent \
    actor_rollout_ref.agent.tool_server_url=$tool_server_url \
    actor_rollout_ref.agent.max_prompt_length=$max_prompt_length \
    actor_rollout_ref.agent.max_response_length=$max_response_length \
    actor_rollout_ref.agent.max_start_length=$max_prompt_length \
    actor_rollout_ref.agent.max_obs_length=$max_obs_length \
    actor_rollout_ref.agent.max_turns=$max_turns \
    actor_rollout_ref.agent.additional_eos_token_ids=$additional_eos_token_ids \
    actor_rollout_ref.agent.mask_observations=$mask_observations \
    actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file \
    actor_rollout_ref.agent.enable_mtrl=$enable_mtrl \
    actor_rollout_ref.agent.max_action_length=$max_action_length \
    actor_rollout_ref.agent.max_concurrent_trajectories=$max_concurrent_trajectories \
    +actor_rollout_ref.agent.retokenization=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.enforce_eager=$enforce_eager \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.temperature=$temperature \
    actor_rollout_ref.rollout.top_p=$top_p \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.n=$n \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.rollout.max_num_seqs=$max_num_seqs \
    actor_rollout_ref.rollout.mode=$rollout_mode \
    actor_rollout_ref.rollout.max_num_batched_tokens=$max_num_batched_tokens \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$max_token_len \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.ref.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$max_token_len \
    critic.optim.lr=1e-5 \
    critic.strategy=$strategy \
    critic.model.path=$model_path \
    critic.model.fsdp_config.fsdp_size=$fsdp_size \
    critic.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    critic.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$wandb_project \
    trainer.experiment_name=$run_name \
    trainer.val_before_train=False \
    trainer.default_hdfs_dir=null \
    trainer.rollout_data_dir=$(pwd)/verl_step_records/$run_name \
    trainer.validation_data_dir=null \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.nnodes=$n_nodes \
    +trainer.remove_previous_ckpt_in_save=True \
    trainer.save_freq=10 \
    trainer.test_freq=20 \
    trainer.total_epochs=2
