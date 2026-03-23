"""
RNN Text Generation - Improved with LSTM
Better memory, bigger model, cleaner training.
"""

import numpy as np
import tensorflow as tf
import keras
import os
import pickle

# ─────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────
SEQ_LENGTH   = 100      # characters the model sees at once
BATCH_SIZE   = 64       # samples per training step
EPOCHS       = 50       # training rounds (more = better, slower)
EMBED_DIM    = 256      # embedding size
RNN_UNITS    = 512      # LSTM memory size
DATA_FILE    = "data/input.txt"
MODEL_DIR    = "saved_model"
VOCAB_FILE   = "saved_model/vocab.pkl"


# ─────────────────────────────────────────
# 2. LOAD & PREPARE DATA
# ─────────────────────────────────────────
def load_data(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()

    # Remove Project Gutenberg header/footer if present
    start = text.find("Chapter 1")
    if start == -1:
        start = 0
    text = text[start:]

    print(f"✅ Loaded text: {len(text):,} characters")
    return text


def build_vocab(text):
    chars = sorted(set(text))
    char2idx = {c: i for i, c in enumerate(chars)}
    idx2char = np.array(chars)
    print(f"✅ Vocabulary size: {len(chars)} unique characters")
    return chars, char2idx, idx2char


def text_to_dataset(text, char2idx, seq_length, batch_size):
    ids = np.array([char2idx[c] for c in text])

    dataset = tf.data.Dataset.from_tensor_slices(ids)
    sequences = dataset.batch(seq_length + 1, drop_remainder=True)

    def split_input_target(seq):
        return seq[:-1], seq[1:]

    dataset = (
        sequences
        .map(split_input_target)
        .shuffle(10_000)
        .batch(batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    return dataset


# ─────────────────────────────────────────
# 3. BUILD MODEL — LSTM upgrade
# ─────────────────────────────────────────
def build_model(vocab_size, embed_dim, rnn_units, batch_size):
    inputs = keras.Input(batch_shape=(batch_size, None))

    x = keras.layers.Embedding(vocab_size, embed_dim)(inputs)

    # LSTM is much better than SimpleRNN at remembering long context
    x = keras.layers.LSTM(rnn_units,
                          return_sequences=True,
                          stateful=True,
                          recurrent_initializer="glorot_uniform")(x)

    # Dropout prevents memorising instead of learning patterns
    x = keras.layers.Dropout(0.2)(x)

    # Second LSTM layer for deeper pattern learning
    x = keras.layers.LSTM(rnn_units // 2,
                          return_sequences=True,
                          stateful=True,
                          recurrent_initializer="glorot_uniform")(x)

    x = keras.layers.Dropout(0.2)(x)

    outputs = keras.layers.Dense(vocab_size)(x)

    model = keras.Model(inputs, outputs)
    return model


# ─────────────────────────────────────────
# 4. TRAIN
# ─────────────────────────────────────────
def train():
    text = load_data(DATA_FILE)
    chars, char2idx, idx2char = build_vocab(text)
    dataset = text_to_dataset(text, char2idx, SEQ_LENGTH, BATCH_SIZE)

    model = build_model(len(chars), EMBED_DIM, RNN_UNITS, BATCH_SIZE)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    )
    model.summary()

    os.makedirs(MODEL_DIR, exist_ok=True)

    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "ckpt_{epoch}.weights.h5"),
        save_weights_only=True,
        save_best_only=False
    )

    # Automatically reduce learning rate if loss stops improving
    reduce_lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="loss", factor=0.5, patience=3, verbose=1
    )

    print("\n🚀 Starting training...\n")
    model.fit(dataset, epochs=EPOCHS, callbacks=[checkpoint_cb, reduce_lr_cb])

    with open(VOCAB_FILE, "wb") as f:
        pickle.dump({"chars": chars, "char2idx": char2idx, "idx2char": idx2char}, f)

    print(f"\n✅ Training complete! Weights saved to '{MODEL_DIR}'")
    return model, chars, char2idx, idx2char


if __name__ == "__main__":
    train()