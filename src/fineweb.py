import os
from pathlib import Path
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
local_dir = str(ROOT_DIR / "data" / "edu_fineweb_mini")
remote_name = "sample-10BT"
shard_size = 5_000_000  # 5M tokens (~10 MB) per shard
num_shards = 4          # 1 val + 3 train = 20M tokens (~40 MB total)

os.makedirs(local_dir, exist_ok=True)

enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens['<|endoftext|>']


def tokenize(doc):
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all()
    return tokens_np.astype(np.uint16)


def write_shard(filename, tokens_np):
    np.save(filename, tokens_np)


fw = load_dataset("HuggingFaceFW/fineweb-edu", name=remote_name, split="train", streaming=True)

shard_index = 0
token_count = 0
all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
progress_bar = None

for doc in fw:
    tokens = tokenize(doc)
    pos = 0

    while pos < len(tokens) and shard_index < num_shards:
        space_left = shard_size - token_count
        take = min(space_left, len(tokens) - pos)
        all_tokens_np[token_count:token_count + take] = tokens[pos:pos + take]
        token_count += take
        pos += take

        if progress_bar is None:
            progress_bar = tqdm(total=shard_size, unit="tokens", desc=f"Shard {shard_index}")
        progress_bar.update(take)

        if token_count == shard_size:
            split = "val" if shard_index == 0 else "train"
            filename = os.path.join(local_dir, f"edufineweb_{split}_{shard_index:06d}.npy")
            write_shard(filename, all_tokens_np)
            progress_bar.close()
            progress_bar = None
            print(f"saved {filename} ({shard_size:,} tokens)")
            shard_index += 1
            token_count = 0

    if shard_index >= num_shards:
        break

print(f"done! saved {shard_index} shards ({shard_index * shard_size:,} tokens) in {local_dir}/", flush=True)
os._exit(0)
