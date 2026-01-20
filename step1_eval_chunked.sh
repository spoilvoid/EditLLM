export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

nums="1000 2000 3000 4000 5000 6000 7000 8000 9000 10000 11000 12000"
for num in $nums
do
python step1_eval.py \
    --tokenizer_dir tokenizer/chunked_tokenizer \
    --model_path checkpoint/step1_sft_v5/checkpoint-${num} \
    --test_dir data/step1_sft_v3/test \
    --output_dir checkpoint/step1_sft_v5/checkpoint-${num} \
    --batch_size 16
done