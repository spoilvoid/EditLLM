# train_smiles_char_bpe.py
from tokenizers import CharBPETokenizer
import argparse


def train_smiles_char_bpe(smiles_txt, vocab_size=512, min_freq=50, out_dir="smiles_char_bpe"):
    """
    在纯 SMILES 文本上，用 CharBPETokenizer 训练一个 SMILES BPE：
    - 初始为字符级
    - 自动学多字符 chunk
    """
    tokenizer = CharBPETokenizer(
        # 不要 lowercase SMILES
        lowercase=False,
    )

    tokenizer.train(
        files=[smiles_txt],
        vocab_size=vocab_size,
        min_frequency=min_freq,
        special_tokens=["[UNK]"],
    )

    # 这个会生成两个文件：vocab.json + merges.txt
    tokenizer.save_model(out_dir)
    print(f"Saved SMILES CharBPE tokenizer to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles_txt", type=str, default="/data4/zengyu/AI4C/edit_llm/data/step0_pretrain/train_smiles.txt")
    ap.add_argument("--vocab_size", type=int, default=512)
    ap.add_argument("--min_freq", type=int, default=50)
    ap.add_argument("--out_dir", type=str, default="smiles_char_bpe")
    args = ap.parse_args()

    train_smiles_char_bpe(
        smiles_txt=args.smiles_txt,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        out_dir=args.out_dir,
    )
