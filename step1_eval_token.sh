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





python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft_token_level_gen_format/final_model \
    --test_dir data/step1_sft_v5/test \
    --output_dir checkpoint/step1_sft_token_level_gen_format/our_testset_stage1 \
    --batch_size 16

python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft_token_level_gen_format/final_model \
    --test_dir data/ChEBI_20_MM/test \
    --output_dir checkpoint/step1_sft_token_level_gen_format/chebi_stage1 \
    --batch_size 16




python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft_token_level_gen_format/final_model \
    --lora_path checkpoint/step2_lora/final_model \
    --test_dir data/step1_sft_v5/test \
    --output_dir checkpoint/step1_sft_token_level_gen_format/our_testset_stage2 \
    --batch_size 16

python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft_token_level_gen_format/final_model \
    --lora_path checkpoint/step2_lora/final_model \
    --test_dir data/ChEBI_20_MM/test \
    --output_dir checkpoint/step1_sft_token_level_gen_format/chebi_stage2 \
    --batch_size 16
