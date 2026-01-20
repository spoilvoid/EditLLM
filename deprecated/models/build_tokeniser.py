import pickle
import argparse
from pathlib import Path
from rdkit import Chem

from test_tokeniser import MolEncTokeniser


MOL_OPT_TOKENS_PATH = "mol_opt_tokens.txt"
PROP_PRED_TOKENS_PATH = "prop_pred_tokens.txt"
NUM_UNUSED_TOKENS = 200
REGEX = "\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9]"


def build_mol_dataset(args):
    dataset = Chembl(args.data_path)
    return dataset


def build_mol_opt_dataset(args):
    dataset = MolOptDataset(args.mol_opt_data_path)
    return dataset


def read_extra_tokens(paths):
    extra_tokens = []
    for path in paths:
        p = Path(path)
        if p.is_file():
            text = p.read_text()
            tokens = text.split("\n")
            tokens = [token for token in tokens if token != ""]
            print(f"Read {len(tokens)} tokens from {path}")
            extra_tokens.extend(tokens)

    return extra_tokens


def build_unused_tokens(num_tokens):
    tokens = []
    for i in range(num_tokens):
        token = f"<UNUSED_{str(i)}>"
        tokens.append(token)

    return tokens


def build_tokeniser(smiles, regex, extra_tokens):
    tokeniser = MolEncTokeniser.from_smiles(smiles, regex, extra_tokens=extra_tokens)
    return tokeniser


def write_tokeniser(args, tokeniser):
    write_path = Path(args.tokeniser_path)
    write_path.parent.mkdir(parents=True, exist_ok=True)
    file_handle = write_path.open("wb")
    pickle.dump(tokeniser, file_handle)
    file_handle.close()


def main(args):
    print("Reading molecule dataset...")
    mol_dataset = build_mol_dataset(args)
    print("Completed reading dataset.")

    print("Reading extra tokens...")
    paths = [args.mol_opt_tokens_path, args.prop_pred_tokens_path]
    extra_tokens = read_extra_tokens(paths)
    unused_tokens = build_unused_tokens(NUM_UNUSED_TOKENS)
    print("Completed reading extra tokens.")

    print("Constructing SMILES strings...")
    mol_smiles = [Chem.MolToSmiles(mol_dataset[idx]) for idx in range(len(mol_dataset))]
    print("Completed SMILES construction.")

    print("Building tokeniser...")
    tokeniser = build_tokeniser(mol_smiles, REGEX, extra_tokens + unused_tokens)
    print("Completed building tokeniser.")

    print("Writing tokeniser...")
    tokeniser.save_vocab(args.tokeniser_path)
    print("Complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Script for training the tokeniser on a dataset.")

    parser.add_argument("--data_path", type=str)
    parser.add_argument("--mol_opt_tokens_path", type=str, default=MOL_OPT_TOKENS_PATH)
    parser.add_argument("--prop_pred_tokens_path", type=str, default=PROP_PRED_TOKENS_PATH)
    parser.add_argument("--tokeniser_path", type=str)

    args = parser.parse_args()
    main(args)
    # Demo: 使用 MolEncTokeniser 对指定的 SMILES 列表进行分词/解码（输入为 "CCo"）
    def demo_decode_smiles():
        smiles_list = ["CCo"]
        tokeniser = MolEncTokeniser.from_smiles(smiles_list, REGEX, extra_tokens=[])
        print("Created MolEncTokeniser")

        for smi in smiles_list:
            print("SMILES:", smi)
            encoded = None

            # 尝试常见的编码/分词接口
            for name in ("encode", "encode_smiles", "tokenize", "tokenise", "tokenize_smiles", "smiles_to_tokens", "to_tokens"):
                fn = getattr(tokeniser, name, None)
                if callable(fn):
                    try:
                        # 有些接口接受单个字符串，有些接受列表
                        try:
                            encoded = fn(smi)
                        except TypeError:
                            encoded = fn([smi])
                        print(f"{name} -> {encoded}")
                        break
                    except Exception:
                        continue

            # 尝试常见的解码/还原接口（如果有编码结果则尝试用其解码）
            if encoded is not None:
                for name in ("decode", "decode_tokens", "detokenize", "detokenise", "tokens_to_smiles", "tokens_to_smiles_list"):
                    fn = getattr(tokeniser, name, None)
                    if callable(fn):
                        try:
                            try:
                                decoded = fn(encoded)
                            except TypeError:
                                decoded = fn([encoded]) if not isinstance(encoded, list) else fn(encoded)
                            print(f"{name} -> {decoded}")
                            break
                        except Exception:
                            continue

    if __name__ == "__main__":
        demo_decode_smiles()