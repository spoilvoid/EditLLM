conda create -n editllm python=3.10
conda activate editllm

pip install numpy==1.26.4
pip install pandas
pip install sentencepiece
pip install rdkit
pip install nltk python_Levenshtein rouge_score
pip install lmdb
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install deepspeed==0.18.2 transformers==4.57.1 datasets==4.4.1 peft==0.17.1

