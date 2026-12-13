import pickle
from pathlib import Path

from .bpe_traing import BPE_trainer


INPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "owt_train.txt"
OUTPUT_PATH = Path("/data/users/songshiyi/owt-train_bpe.pkl")


def main():
    trainer = BPE_trainer(
        input_path=INPUT_PATH,
        special_tokens=["<|endoftext|>"],
        vocab_size=32_000,
    )
    vocab, merges = trainer.train()
    with OUTPUT_PATH.open("wb") as output:
        pickle.dump((vocab, merges), output)
    print(f"Saved {len(vocab)} vocabulary entries and {len(merges)} merges to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
