# RNN Text Generation with LSTM

A character-level text generator built with TensorFlow/Keras. Train a two-layer LSTM on any plain-text corpus, then generate new text in the same style.

The included example uses *Pride and Prejudice* by Jane Austen.

---

## Project Structure

```
.
├── data/
│   └── input.txt        # Training corpus (plain text)
├── saved_model/
│   ├── vocab.pkl        # Saved vocabulary (created after training)
│   └── ckpt_*.weights.h5  # Model checkpoints (created after training)
├── train.py             # Train the LSTM model
├── generate.py          # Generate text from a trained model
└── requirements.txt     # Python dependencies
```

---

## Requirements

- Python 3.8+
- TensorFlow 2.12+
- NumPy 1.23+

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Add your training data

Place a plain `.txt` file at `data/input.txt`. The model will train on whatever text you provide. Longer and more consistent corpora produce better results — aim for at least 500 KB of text.

### 2. Train the model

```bash
python train.py
```

Training runs for 50 epochs by default. Checkpoints are saved to `saved_model/` after every epoch, so training can be interrupted and resumed. A `vocab.pkl` file is also saved, which `generate.py` needs at inference time.

Expected output:

```
✅ Loaded text: 717,970 characters
✅ Vocabulary size: 85 unique characters
🚀 Starting training...
Epoch 1/50 ...
```

### 3. Generate text

```bash
python generate.py
```

You'll be prompted for three inputs:

| Prompt | Description | Example |
|---|---|---|
| Seed string | The opening text the model continues from | `It is a truth` |
| Temperature | Controls randomness (0.2–1.5) | `0.8` |
| Output length | Number of characters to generate | `500` |

---

## Configuration

Key hyperparameters are defined at the top of `train.py`:

| Parameter | Default | Description |
|---|---|---|
| `SEQ_LENGTH` | `100` | Characters seen per training step |
| `BATCH_SIZE` | `64` | Samples per gradient update |
| `EPOCHS` | `50` | Training rounds |
| `EMBED_DIM` | `256` | Character embedding size |
| `RNN_UNITS` | `512` | LSTM hidden units (first layer) |

For a smaller corpus or faster experimentation, reduce `EPOCHS` to 10–20 and `RNN_UNITS` to 256.

---

## How It Works

1. **Vocabulary** — Every unique character in the training text becomes a token. There is no word-level tokenisation.
2. **Embedding** — Each token ID is mapped to a 256-dimensional dense vector.
3. **Two LSTM layers** — A 512-unit LSTM followed by a 256-unit LSTM learn sequential patterns. Dropout (0.2) is applied after each layer to reduce overfitting.
4. **Output** — A dense layer projects to logits over the full vocabulary. During generation, a temperature-scaled softmax turns these into a probability distribution, and the next character is sampled from it.
5. **Temperature** — Values below 1.0 make the model more conservative (higher-probability characters are favoured). Values above 1.0 increase randomness and creativity.

---

## Tips

- **More epochs = better quality**, but diminishing returns set in around epoch 30–40 for a typical novel-sized corpus.
- **Lower temperature** (e.g. `0.4`) produces grammatically cleaner but more repetitive output.
- **Higher temperature** (e.g. `1.2`) produces more surprising output but may lose coherence.
- The seed string should use characters present in the training text. Unknown characters are silently dropped.
- Training on a GPU is strongly recommended for corpora larger than 1 MB.

---
