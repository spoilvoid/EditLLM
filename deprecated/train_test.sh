export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MASTER_PORT=$(shuf -n 1 -i 10000-65535)

# 建议先把下面 JSON 存成 ds_single_gpu_z1_bf16.json （内容见下）
deepspeed --include localhost:0 \
    --master_addr 127.0.0.1 --master_port $MASTER_PORT \
    train.py \
    --tokenizer_dir /data4/zengyu/AI4C/edit_llm/model/aggregated_tokens \
    --base_model /data2/zengyu/models/Llama-2-7B-hf \
    --train_jsonl /data4/zengyu/AI4C/edit_llm/data/sample_train.jsonl \
    --eval_jsonl  /data4/zengyu/AI4C/edit_llm/data/sample_eval.jsonl  \
    --output_dir  ./checkpoint \
    --epochs 1 \
    --batch_size 1 \
    --grad_accum 16 \
    --max_len 1024 \
    --lr_backbone 5e-6 \
    --lr_embeddings 2e-4 \
    --ds_config /data4/zengyu/AI4C/edit_llm/config/deepspeed.json