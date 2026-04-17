set -xeuo pipefail

# 如果跑不通，主要可以调整一下GEN_BATCH_SIZE & TRAIN_BATCH_SIZE、MAX_RESPONSE_LENGTH、MAX_BATCHED_TOKENS
# 然后去降低一下response length

# -----------------------------
# Weights & Biases
# -----------------------------
export WANDB_API_KEY=${WANDB_API_KEY:-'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'}

# -----------------------------
# Workspace-relative paths
# -----------------------------
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORKSPACE_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)

DATA_DIR="${WORKSPACE_ROOT}/data"
TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/dapo-math-17k.parquet}"

AIME24_VAL_FILE="${WORKSPACE_ROOT}/data/aime24/test.parquet"
IFEVAL_VAL_FILE="${WORKSPACE_ROOT}/data/ifeval/test.parquet"
VAL_FILES="['${AIME24_VAL_FILE}','${IFEVAL_VAL_FILE}']"

ROLLOUT_DIR="${WORKSPACE_ROOT}/rollout"
CKPT_ROOT="${CKPT_ROOT:-${WORKSPACE_ROOT}/checkpoints/verl_exp}"
LOG_DIR="${WORKSPACE_ROOT}/logs"

# -----------------------------
# Model / Experiment
# -----------------------------
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B-Base}"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${WORKSPACE_ROOT}/models/Qwen3-8B-Base}"
MODEL_PATH="${MODEL_PATH:-${MODEL_LOCAL_DIR}}"

PROJECT_NAME=${PROJECT_NAME:-RLVR_MATH_VIF_BALANCE}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-Qwen3-8B-Base_DAPO_trainset_n8_1node_h800}

TRAIN_ROLLOUT_DIR="${ROLLOUT_DIR}/train_rollout/${PROJECT_NAME}/${EXPERIMENT_NAME}"
VAL_ROLLOUT_DIR="${ROLLOUT_DIR}/val_rollout/${PROJECT_NAME}/${EXPERIMENT_NAME}"
LOCAL_CKPT_DIR="${CKPT_ROOT}/${PROJECT_NAME}/${EXPERIMENT_NAME}"
LOG_FILE="${LOG_DIR}/$(date +"%Y%m%d_%H%M%S")_${PROJECT_NAME}_${EXPERIMENT_NAME}.log"

# -----------------------------
# Cluster / Runtime
# -----------------------------
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

export VLLM_WORKER_MULTIPROC_METHOD=spawn
# expandable_segments is incompatible with vLLM CuMemAllocator when TP>1
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cleanup() {
    ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

# -----------------------------
# Training hyperparameters
# -----------------------------
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-384}  # 1536
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-720}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}    # 以前是8192，可以观察mean length调整得更长

ROLLOUT_N=${ROLLOUT_N:-16}  # 以前是8，现在改成16
VAL_N=${VAL_N:-32}  # 以前是16，现在改成32
ROLLOUT_TP=${ROLLOUT_TP:-4}
ULYSSES_SP=${ULYSSES_SP:-1}

ACTOR_LR=${ACTOR_LR:-1e-6}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.8}

ACTOR_MAX_TOKEN_LEN=${ACTOR_MAX_TOKEN_LEN:-10240}
REF_MAX_TOKEN_LEN=${REF_MAX_TOKEN_LEN:-10240}
ROLLOUT_LOGPROB_MAX_TOKEN_LEN=${ROLLOUT_LOGPROB_MAX_TOKEN_LEN:-10240}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384}

SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-10}

mkdir -p "${ROLLOUT_DIR}" "${CKPT_ROOT}" "${TRAIN_ROLLOUT_DIR}" "${VAL_ROLLOUT_DIR}" "${LOCAL_CKPT_DIR}" "${LOG_DIR}"

{
echo "========== RUN START $(date +"%Y-%m-%d %H:%M:%S") =========="
echo "SCRIPT: $(basename "$0")"
echo "PROJECT_NAME=${PROJECT_NAME}"
echo "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "MODEL_ID=${MODEL_ID}"
echo "NNODES=${NNODES}  NGPUS_PER_NODE=${NGPUS_PER_NODE}"
echo "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}  GEN_BATCH_SIZE=${GEN_BATCH_SIZE}"
echo "MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH}  MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH}"
echo "TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS}"
echo "=============================================="
} >> "${LOG_FILE}"

# -----------------------------
# Hugging Face cache / download
# -----------------------------
export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/.hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_HUB_ETAG_TIMEOUT=120
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_DISABLE_XET=1

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${MODEL_LOCAL_DIR}"

# Optional mirror. Set USE_HF_MIRROR=1 to enable.
if [[ "${USE_HF_MIRROR:-0}" == "1" ]]; then
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
else
    unset HF_ENDPOINT || true
fi

# Download once if local model is missing.
if [[ ! -f "${MODEL_LOCAL_DIR}/config.json" ]]; then
    echo "Local model not found at ${MODEL_LOCAL_DIR}"
    echo "Downloading ${MODEL_ID} ..."
    hf download "${MODEL_ID}" --local-dir "${MODEL_LOCAL_DIR}"
fi

# After local download/check, force offline use during training.


    # +actor_rollout_ref.model.override_config.attn_implementation=eager \
    # +actor_rollout_ref.ref.model.override_config.attn_implementation=eager \
export HF_HUB_OFFLINE=1
unset HF_ENDPOINT || true

if [[ ! -f "${MODEL_LOCAL_DIR}/config.json" ]]; then
    echo "Model download/check failed: ${MODEL_LOCAL_DIR}/config.json not found" >&2
    exit 1
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    reward.reward_manager.name=dapo \
    +reward_model.reward_kwargs.max_resp_len=${MAX_RESPONSE_LENGTH} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=True \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=4096 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=1 \
    algorithm.use_kl_in_reward=False \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=acc \
    +algorithm.filter_groups.max_num_gen_batches=10 \
    trainer.critic_warmup=0 \
    \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILES}" \
    data.reward_fn_key=data_source \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    +data.gen_batch_size=${GEN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.dataloader_num_workers=8 \
    data.truncation=left \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.tokenizer_path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.trust_remote_code=False \
    +actor_rollout_ref.model.override_config.torch_dtype=bfloat16 \
    \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${ULYSSES_SP} \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_MAX_TOKEN_LEN} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${ULYSSES_SP} \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=False \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    \
    actor_rollout_ref.nccl_timeout=1200 \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH} \
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.disable_log_stats=True \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ROLLOUT_LOGPROB_MAX_TOKEN_LEN} \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.nnodes=${NNODES} \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.balance_batch=True \
    trainer.val_before_train=True \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=200 \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    trainer.resume_mode=auto \
    trainer.default_local_dir="${LOCAL_CKPT_DIR}" \
    trainer.rollout_data_dir="${TRAIN_ROLLOUT_DIR}" \
    trainer.validation_data_dir="${VAL_ROLLOUT_DIR}" \
    "$@" 2>&1 | tee -a "${LOG_FILE}"
