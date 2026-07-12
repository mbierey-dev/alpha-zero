# Learning / demonstration notebooks

A short series of notebooks that build intuition for this AlphaZero-for-chess implementation (`../src`).
They run **on CPU** and start from a **randomly initialised network** — they teach the *mechanics*,
not playing strength.

Run them in order:

1. **`01_board_encoding.ipynb`** — how a position becomes the `8×8×22` input tensor, and how a move
   becomes one index in the `4672`-move policy space. Pure NumPy, fast.
2. **`02_mcts_explained.ipynb`** — what one MCTS simulation does (select → expand → evaluate → backup),
   the PUCT rule, and how the policy/value heads guide the search. Shows how the visit-count "search
   policy" differs from the raw network policy. ~seconds.
3. **`03_training.ipynb`** — generates a little self-play data and trains the net (loss over time),
   with `timeit` measurements of one self-play game, one batch, and one epoch so you can see where the
   wall-clock goes. The training cell is interruptible; ~9 min end-to-end as shipped (mostly self-play).
4. **`03b_economics.ipynb`** — the *learning economics*: parameters (~61 M), samples per weight update,
   FLOPs per forward pass, and the compute/data/time gap to DeepMind's AlphaZero. Runs standalone in
   seconds (fresh net + a small stand-in dataset).

## Setup

The project uses **poetry** with an in-project `.venv` (Python 3.12 via pyenv).

```bash
# from the repo root
poetry env use ~/.pyenv/versions/3.12.12/bin/python
poetry install
poetry run python -m ipykernel install --user --name alphazero-chess \
    --display-name "AlphaZero Chess (poetry)"

# launch jupyter and pick the "AlphaZero Chess (poetry)" kernel
poetry run jupyter lab            # then open notebooks/

# or run a notebook headlessly:
poetry run jupyter nbconvert --to notebook --execute --inplace notebooks/01_board_encoding.ipynb
```

## Dependency note

The original `src/requirements.txt` is a 2018 Windows Anaconda dump (`torch==1.0.0`, `pywin32`, …) and
**cannot be installed on arm64 macOS**. `pyproject.toml` therefore installs the meaningful runtime
subset (torch 2.x, numpy, matplotlib, pandas, jupyter) at current versions. The original code runs on
these unchanged, apart from minor deprecation warnings (`F.tanh`, scheduler-ordering).

## One source change

`src/MCTS_chess.py` originally hard-coded `.cuda()` in `UCT_search`, which crashes without an NVIDIA
GPU. It now uses a module-level `device` that falls back to CPU when CUDA is unavailable (and still uses
CUDA when present). This is the only edit to the original source.
