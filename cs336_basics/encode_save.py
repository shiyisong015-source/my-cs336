from .tokenizer import tokenizer
import argparse
import numpy as np
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


def encode_save(bpe_file_name,encode_file,output_file):
    model = tokenizer.from_files(
    bpe_file_name,
    special_tokens=["<|endoftext|>"],
    )
    with open(encode_file,'r',encoding="utf-8") as f,open(output_file,'wb') as out:
        ids=model.encode_iterable(f)
        while True:
            batch=np.fromiter(islice(ids,65536),dtype=np.uint16)
            if batch.size ==0:
                break
            batch.tofile(out)


def main():
    parser = argparse.ArgumentParser(description="Encode a text file as raw uint16 token IDs.")
    parser.add_argument("bpe_file", type=Path, help="Pickle containing vocabulary and merges")
    parser.add_argument("input_file", type=Path, help="UTF-8 text file to encode")
    parser.add_argument("output_file", type=Path, help="Destination .bin file")
    args = parser.parse_args()

    if args.output_file.exists() or args.output_file.is_symlink():
        parser.error(f"output file already exists: {args.output_file}")

    with TemporaryDirectory(dir=args.output_file.parent, prefix=".encode-") as temp_dir:
        temporary_output = Path(temp_dir) / "tokens.bin"
        encode_save(args.bpe_file, args.input_file, temporary_output)
        args.output_file.hardlink_to(temporary_output)

    count = args.output_file.stat().st_size // np.dtype(np.uint16).itemsize
    print(f"Saved {count:,} uint16 token IDs to {args.output_file}")


if __name__ == "__main__":
    main()
