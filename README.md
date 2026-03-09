# makemore

A character-level name generation model using a WaveNet-style hierarchical architecture, inspired by Andrej Karpathy's makemore series.

## Overview

makemore trains a neural network on a dataset of ~32,000 names and learns to generate new, plausible-sounding names character by character. It uses a hierarchical MLP that progressively fuses character context in a tree structure, similar to WaveNet's dilated convolutions.

## Architecture

The model processes an 8-character context window through 3 hierarchical layers, halving the sequence at each step:

```
[8 chars] -> embed -> [8, embed_dim]
  -> flatten(2) -> Linear -> BatchNorm -> LeakyReLU  # bigrams   [4, hidden]
  -> flatten(2) -> Linear -> BatchNorm -> LeakyReLU  # 4-grams   [2, hidden]
  -> flatten(2) -> Linear -> BatchNorm -> LeakyReLU  # 8-grams   [1, hidden]
  -> Linear -> [vocab_size]
```

Each `flatten_consecutive(2)` step pairs adjacent representations before projecting, allowing the model to build hierarchical n-gram features rather than flattening all context at once.

## Results

- **Test loss**: 1.97 (cross-entropy)
- Best hyperparameters found via search: `lr=0.0003`, `hidden_dim=256`, `embed_dim=64`, `block_size=8`

## Project Structure

```
makemore/
├── model.py        # MakemoreNeuralNetwork (WaveNet-style MLP)
├── data.py         # Name loading, train/val/test split, MakemoreDataset
├── training.py     # train(), evaluate(), generate(), calculate_initial_loss()
├── utils.py        # save_model(), load_model(), hyperparameter_search()
├── diagnostics.py  # TrainingDiagnostics — update ratios, activations, gradients
├── config.py       # Device detection (MPS / CUDA / CPU)
├── main.py         # Full training pipeline
└── names.txt       # ~32k training names
```

## Usage

```bash
# Install dependencies
uv sync

# Run full training pipeline (hyperparameter search + final training + name generation)
python main.py
```

The pipeline will:
1. Run a hyperparameter search over hidden dims and learning rates
2. Train a final model with the best params and full diagnostics
3. Save the model to `makemore_model.pt`
4. Save diagnostic plots to `diagnostics/`
5. Print generated names

## Dependencies

- Python 3.13+
- PyTorch 2.10+
- NumPy, scikit-learn, matplotlib
