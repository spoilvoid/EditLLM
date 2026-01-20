export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=1

# nums="1000 2000 3000 4000 5000 6000 7000 8000 9000 10000 11000 12000 13000 14000"
# for num in $nums
# do
# python step1_eval.py \
#     --tokenizer_dir tokenizer/aggregated_tokenizer \
#     --model_path checkpoint/step1_sft_token_level_v2/checkpoint-${num} \
#     --test_dir data/step1_sft_v3/test \
#     --output_dir checkpoint/step1_sft_token_level_v2/checkpoint-${num} \
#     --batch_size 16
# done

python step0_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step0_pretrain_v1_merged \
    --batch_size 8
    