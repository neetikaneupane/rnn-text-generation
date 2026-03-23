"""
RNN Text Generation — Generate new text using the trained LSTM model.
Run this after train.py has finished.
"""

import numpy as np
import tensorflow as tf
import keras
import pickle
import glob
import os

MODEL_DIR  = "saved_model"
VOCAB_FILE = "saved_model/vocab.pkl"
EMBED_DIM  = 256
RNN_UNITS  = 512


# ─────────────────────────────────────────
# Load vocab saved during training
# ─────────────────────────────────────────
def load_vocab():
    with open(VOCAB_FILE, "rb") as f:
        data = pickle.load(f)
    return data["chars"], data["char2idx"], data["idx2char"]


# ─────────────────────────────────────────
# Rebuild model with batch_size=1 for generation
# ─────────────────────────────────────────
def build_generation_model(vocab_size, embed_dim, rnn_units):
    inputs = keras.Input(batch_shape=(1, None))
    x = keras.layers.Embedding(vocab_size, embed_dim)(inputs)
    x = keras.layers.LSTM(rnn_units,
                          return_sequences=True,
                          stateful=True,
                          recurrent_initializer="glorot_uniform")(x)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.LSTM(rnn_units // 2,
                          return_sequences=True,
                          stateful=True,
                          recurrent_initializer="glorot_uniform")(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(vocab_size)(x)
    model = keras.Model(inputs, outputs)
    return model


# ─────────────────────────────────────────
# Load latest checkpoint weights
# ─────────────────────────────────────────
def load_weights(model):
    files = glob.glob(os.path.join(MODEL_DIR, "ckpt_*.weights.h5"))
    if not files:
        raise FileNotFoundError(
            f"No checkpoint found in '{MODEL_DIR}'. "
            "Please run train.py first!"
        )
    latest = max(files, key=lambda f: int(f.split("ckpt_")[1].split(".weights")[0]))
    model.load_weights(latest)
    print(f"✅ Loaded weights from: {latest}")
    return model


# ─────────────────────────────────────────
# Generate text
# ─────────────────────────────────────────
def generate_text(model, char2idx, idx2char, start_string, num_chars=500, temperature=1.0):
    """
    temperature controls creativity:
      < 1.0  → more predictable / conservative
      = 1.0  → balanced
      > 1.0  → more surprising / random
    """
    # Filter out any characters not in vocabulary
    filtered = [c for c in start_string if c in char2idx]
    if not filtered:
        print("⚠️  Seed characters not found in vocabulary. Using first vocab character.")
        filtered = [idx2char[0]]

    input_ids = tf.expand_dims([char2idx[c] for c in filtered], 0)

    generated = []

    for _ in range(num_chars):
        predictions = model(input_ids)          # [1, seq, vocab]
        predictions = tf.squeeze(predictions, 0)  # [seq, vocab]
        predictions = predictions[-1] / temperature

        predicted_id = tf.random.categorical(
            tf.expand_dims(predictions, 0), num_samples=1
        )
        predicted_id = int(predicted_id[0, 0])

        input_ids = tf.expand_dims([predicted_id], 0)
        generated.append(idx2char[predicted_id])

    return "".join(filtered) + "".join(generated)


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
if __name__ == "__main__":
    chars, char2idx, idx2char = load_vocab()
    vocab_size = len(chars)

    model = build_generation_model(vocab_size, EMBED_DIM, RNN_UNITS)
    model = load_weights(model)

    print("\n" + "=" * 60)
    print("         🤖 RNN TEXT GENERATOR (LSTM)")
    print("=" * 60)
    print("\nTip: Use a seed that matches your training text style.")
    print("     e.g. 'It is a truth' for Pride & Prejudice\n")

    seed = input("Enter a seed string to start generation: ").strip()
    if not seed:
        seed = idx2char[0]

    try:
        temp = float(input("Temperature (0.2–1.5, default 0.8): ") or "0.8")
    except ValueError:
        temp = 0.8

    try:
        length = int(input("Number of characters to generate (default 500): ") or "500")
    except ValueError:
        length = 500

    print("\n" + "-" * 60)
    result = generate_text(model, char2idx, idx2char,
                           start_string=seed,
                           num_chars=length,
                           temperature=temp)
    print(result)
    print("-" * 60)