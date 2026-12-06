# GPT From Scratch

PyTorch implementations of GPT models built from scratch, covering both a character-level Transformer walkthrough on Tiny Shakespeare and a GPT-2 architecture training script with FineWeb-Edu data sharding.

## Project Structure

```text
.
├── data/
│   ├── input.txt              # Tiny Shakespeare dataset
│   └── edu_fineweb_mini/      # Tokenized FineWeb-Edu .npy shards (gitignored)
├── notebooks/
│   └── gpt-dev.ipynb          # Character-level GPT walkthrough notebook
├── src/
│   ├── fineweb.py             # Downloads & tokenizes FineWeb-Edu shards
│   └── train.py               # GPT-2 model & training script
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. **Generate FineWeb-Edu dataset shards** (downloads and tokenizes 4 shards, ~20M tokens, into `data/edu_fineweb_mini/`):
   ```bash
   python src/fineweb.py
   ```

2. **Run the GPT-2 training & sampling script**:
   ```bash
   python src/train.py
   ```

3. **Explore the character-level GPT notebook**:
   Open `notebooks/gpt-dev.ipynb` in Jupyter or VS Code and run the cells against `data/input.txt`.
