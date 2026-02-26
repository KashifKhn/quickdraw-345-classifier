#!/usr/bin/env python3

import os
import numpy as np
import urllib.request
import urllib.parse
import json
import time
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

print(f"TensorFlow: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs: {gpus}")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

SAMPLES_PER_CLASS = 8000
IMAGE_SIZE = 28
BATCH_SIZE = 1024
EPOCHS = 60
INITIAL_LR = 1e-3
WARMUP_EPOCHS = 3
DROPOUT_RATE = 0.3
VAL_SPLIT = 0.15
DOWNLOAD_WORKERS = 20
SEED = 42
OUT_DIR = '/kaggle/working'

np.random.seed(SEED)
tf.random.set_seed(SEED)

cat_url = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
urllib.request.urlretrieve(cat_url, os.path.join(OUT_DIR, "categories.txt"))
with open(os.path.join(OUT_DIR, "categories.txt")) as f:
    categories = sorted([line.strip() for line in f if line.strip()])

NUM_CLASSES = len(categories)
print(f"Categories: {NUM_CLASSES}")

with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
    f.write("\n".join(categories) + "\n")

GCS_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"


def download_category(args):
    idx, name = args
    encoded = urllib.parse.quote(name, safe='')
    url = f"{GCS_BASE}{encoded}.npy"
    local = f"/tmp/qd_{idx}.npy"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, local)
            data = np.load(local)
            n = min(SAMPLES_PER_CLASS, len(data))
            if len(data) > SAMPLES_PER_CLASS:
                rng = np.random.RandomState(SEED + idx)
                chosen = rng.choice(len(data), SAMPLES_PER_CLASS, replace=False)
                samples = data[chosen].copy()
                n = SAMPLES_PER_CLASS
            else:
                samples = data[:n].copy()
            del data
            os.remove(local)
            return idx, samples.astype(np.uint8), n
        except Exception as e:
            if os.path.exists(local):
                os.remove(local)
            if attempt == 2:
                print(f"Failed {name}: {e}")
                return idx, None, 0
            time.sleep(2 * (attempt + 1))
    return idx, None, 0


t0 = time.time()
results = [None] * NUM_CLASSES
with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
    futures = {pool.submit(download_category, (i, c)): i for i, c in enumerate(categories)}
    done = 0
    for future in as_completed(futures):
        idx, data, n = future.result()
        results[idx] = (data, n)
        done += 1
        if done % 50 == 0 or done == NUM_CLASSES:
            print(f"Downloaded: {done}/{NUM_CLASSES} ({time.time() - t0:.0f}s)")

ok = [(i, d, n) for i, (d, n) in enumerate(results) if d is not None]
failed = [categories[i] for i, (d, n) in enumerate(results) if d is None]
print(f"Done: {len(ok)}/{NUM_CLASSES} in {time.time() - t0:.0f}s")
if failed:
    print(f"Failed: {failed[:10]}")

if len(ok) < NUM_CLASSES:
    ok_indices = [i for i, _, _ in ok]
    categories = [categories[i] for i in ok_indices]
    NUM_CLASSES = len(categories)
    with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
        f.write("\n".join(categories) + "\n")

all_X, all_y = [], []
for new_idx, (_, data, n) in enumerate(ok):
    all_X.append(data)
    all_y.extend([new_idx] * n)

X = np.concatenate(all_X, axis=0)
y = np.array(all_y, dtype=np.int32)
del all_X, all_y, results, ok
gc.collect()

total_samples = len(X)
print(f"Total: {total_samples:,} samples, {NUM_CLASSES} classes ({X.nbytes / 1e9:.2f} GB)")

X = X.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
perm = np.random.RandomState(SEED).permutation(len(X))
X, y = X[perm], y[perm]

val_n = int(len(X) * VAL_SPLIT)
X_val, y_val = X[:val_n], y[:val_n]
X_train, y_train = X[val_n:], y[val_n:]
del X, y, perm
gc.collect()

print(f"Train: {len(X_train):,}  Val: {len(X_val):,}")

augmentation = keras.Sequential([
    layers.RandomRotation(0.08, fill_mode='constant', fill_value=0.0),
    layers.RandomTranslation(0.08, 0.08, fill_mode='constant', fill_value=0.0),
    layers.RandomZoom((-0.05, 0.1), fill_mode='constant', fill_value=0.0),
], name='aug')


def preprocess(image, label):
    return tf.cast(image, tf.float32) / 255.0, label


train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(min(len(X_train), 200000), seed=SEED, reshuffle_each_iteration=True)
    .batch(BATCH_SIZE)
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)

del X_train, y_train
gc.collect()


def res_block(x, filters, stride=1):
    shortcut = x
    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def se_block(x, ratio=16):
    f = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(max(f // ratio, 4), activation='relu')(se)
    se = layers.Dense(f, activation='sigmoid')(se)
    se = layers.Reshape([1, 1, f])(se)
    return layers.Multiply()([x, se])


def build_model(num_classes):
    inp = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name='image')

    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = res_block(x, 64)
    x = res_block(x, 64)
    x = se_block(x)

    x = res_block(x, 128, stride=2)
    x = res_block(x, 128)
    x = res_block(x, 128)
    x = se_block(x)

    x = res_block(x, 256, stride=2)
    x = res_block(x, 256)
    x = res_block(x, 256)
    x = se_block(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    return Model(inp, out, name='quickdraw_se_resnet')


model = build_model(NUM_CLASSES)
model.summary()
print(f"Parameters: {model.count_params():,}")

steps_per_epoch = int(np.ceil(total_samples * (1 - VAL_SPLIT) / BATCH_SIZE))
total_steps = steps_per_epoch * EPOCHS
warmup_steps = steps_per_epoch * WARMUP_EPOCHS


class WarmupCosineSchedule(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, lr, warmup, total):
        super().__init__()
        self.lr = lr
        self.warmup = float(warmup)
        self.total = float(total)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_lr = self.lr * (step / tf.maximum(self.warmup, 1.0))
        cos_frac = (step - self.warmup) / tf.maximum(self.total - self.warmup, 1.0)
        cos_lr = self.lr * 0.5 * (1.0 + tf.cos(3.14159265 * tf.minimum(cos_frac, 1.0)))
        return tf.where(step < self.warmup, warmup_lr, cos_lr)

    def get_config(self):
        return {'lr': self.lr, 'warmup': self.warmup, 'total': self.total}


schedule = WarmupCosineSchedule(INITIAL_LR, warmup_steps, total_steps)
optimizer = keras.optimizers.Adam(learning_rate=schedule)

model.compile(
    optimizer=optimizer,
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

best_path = os.path.join(OUT_DIR, 'best_model.keras')
callbacks = [
    keras.callbacks.ModelCheckpoint(
        best_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.TerminateOnNaN(),
]

print(f"Steps/epoch: {steps_per_epoch}  Total steps: {total_steps}  Warmup: {warmup_steps}")

train_start = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)
train_time = time.time() - train_start
print(f"Training: {train_time / 60:.1f} min")

try:
    best_model = keras.models.load_model(best_path)
except Exception:
    best_model = model

val_loss, val_acc = best_model.evaluate(val_ds, verbose=0)
print(f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc * 100:.2f}%")

y_pred_probs = best_model.predict(val_ds, verbose=0)
y_true = y_val

top1 = float(np.mean(np.argmax(y_pred_probs, axis=1) == y_true))
sorted_preds = np.argsort(y_pred_probs, axis=1)
top3 = float(np.mean([y_true[i] in sorted_preds[i, -3:] for i in range(len(y_true))]))
top5 = float(np.mean([y_true[i] in sorted_preds[i, -5:] for i in range(len(y_true))]))
top10 = float(np.mean([y_true[i] in sorted_preds[i, -10:] for i in range(len(y_true))]))

print(f"Top-1: {top1*100:.2f}%  Top-3: {top3*100:.2f}%  Top-5: {top5*100:.2f}%  Top-10: {top10*100:.2f}%")

per_class_correct = np.zeros(NUM_CLASSES)
per_class_total = np.zeros(NUM_CLASSES)
preds = np.argmax(y_pred_probs, axis=1)
for i in range(len(y_true)):
    per_class_total[y_true[i]] += 1
    if preds[i] == y_true[i]:
        per_class_correct[y_true[i]] += 1

per_class_acc = per_class_correct / np.maximum(per_class_total, 1)
worst_10 = np.argsort(per_class_acc)[:10]
best_10 = np.argsort(per_class_acc)[-10:][::-1]

print("\nWorst 10 categories:")
for idx in worst_10:
    print(f"  {categories[idx]:30s} {per_class_acc[idx] * 100:.1f}%")

print("\nBest 10 categories:")
for idx in best_10:
    print(f"  {categories[idx]:30s} {per_class_acc[idx] * 100:.1f}%")

converter_f16 = tf.lite.TFLiteConverter.from_keras_model(best_model)
converter_f16.optimizations = [tf.lite.Optimize.DEFAULT]
converter_f16.target_spec.supported_types = [tf.float16]
tflite_f16 = converter_f16.convert()

f16_path = os.path.join(OUT_DIR, 'quickdraw_model.tflite')
with open(f16_path, 'wb') as f:
    f.write(tflite_f16)
f16_mb = os.path.getsize(f16_path) / (1024 * 1024)
print(f"Float16: {f16_mb:.2f} MB")

int8_path = None
int8_mb = 0
try:
    converter_i8 = tf.lite.TFLiteConverter.from_keras_model(best_model)
    converter_i8.optimizations = [tf.lite.Optimize.DEFAULT]
    X_repr = X_val[:1000].astype(np.float32) / 255.0

    def repr_dataset():
        for i in range(len(X_repr)):
            yield [X_repr[i:i + 1]]

    converter_i8.representative_dataset = repr_dataset
    converter_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_i8.inference_input_type = tf.uint8
    converter_i8.inference_output_type = tf.uint8
    tflite_i8 = converter_i8.convert()

    int8_path = os.path.join(OUT_DIR, 'quickdraw_model_int8.tflite')
    with open(int8_path, 'wb') as f:
        f.write(tflite_i8)
    int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
    print(f"Int8: {int8_mb:.2f} MB")
except Exception as e:
    print(f"Int8 skipped: {e}")

interp = tf.lite.Interpreter(model_path=f16_path)
interp.allocate_tensors()
inp_d = interp.get_input_details()[0]
out_d = interp.get_output_details()[0]
print(f"Input: {inp_d['shape']} {inp_d['dtype']}  Output: {out_d['shape']} {out_d['dtype']}")

n_check = min(1000, len(X_val))
X_check = X_val[:n_check].astype(np.float32) / 255.0
tflite_correct = 0
for i in range(n_check):
    interp.set_tensor(inp_d['index'], X_check[i:i + 1])
    interp.invoke()
    if np.argmax(interp.get_tensor(out_d['index'])) == y_val[i]:
        tflite_correct += 1
tflite_acc = tflite_correct / n_check
print(f"TFLite accuracy: {tflite_acc * 100:.2f}%")

hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
with open(os.path.join(OUT_DIR, 'training_history.json'), 'w') as f:
    json.dump(hist, f, indent=2)

metadata = {
    "model_name": "quickdraw_345_se_resnet",
    "description": "Quick Draw doodle classifier — 345 categories, Flutter on-device inference",
    "version": "1.0.0",
    "num_classes": NUM_CLASSES,
    "image_size": IMAGE_SIZE,
    "channels": 1,
    "color_mode": "grayscale",
    "input_shape": [1, IMAGE_SIZE, IMAGE_SIZE, 1],
    "output_shape": [1, NUM_CLASSES],
    "input_dtype": "float32",
    "normalization": "divide_by_255",
    "background_value": "1.0 (white)",
    "stroke_value": "0.0 (black)",
    "accuracy": {
        "top1": round(top1, 4),
        "top3": round(top3, 4),
        "top5": round(top5, 4),
        "top10": round(top10, 4),
        "tflite_f16": round(tflite_acc, 4),
    },
    "model_files": {
        "float16": {"filename": "quickdraw_model.tflite", "size_mb": round(f16_mb, 2)},
        "int8": {"filename": "quickdraw_model_int8.tflite", "size_mb": round(int8_mb, 2)} if int8_path else None,
    },
    "training": {
        "architecture": "SE-ResNet (64->128->256)",
        "dataset": "Google Quick Draw numpy bitmaps",
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples": total_samples,
        "train_samples": total_samples - val_n,
        "val_samples": val_n,
        "epochs_trained": len(hist.get('accuracy', [])),
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam + WarmupCosineDecay",
        "augmentation": ["rotation(+-8%)", "translation(+-8%)", "zoom(-5%,+10%)"],
        "training_time_minutes": round(train_time / 60, 1),
    },
    "categories": categories,
}
with open(os.path.join(OUT_DIR, 'model_metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\nTop-1: {top1*100:.2f}%  Top-3: {top3*100:.2f}%  Top-5: {top5*100:.2f}%  Top-10: {top10*100:.2f}%")
print(f"Float16: {f16_mb:.2f} MB  Int8: {int8_mb:.2f} MB  Classes: {NUM_CLASSES}  Time: {train_time/60:.1f} min")
for fname in sorted(os.listdir(OUT_DIR)):
    fpath = os.path.join(OUT_DIR, fname)
    if os.path.isfile(fpath):
        sz = os.path.getsize(fpath)
        print(f"  {fname}: {sz/1024/1024:.2f} MB" if sz > 1024 * 1024 else f"  {fname}: {sz/1024:.1f} KB")
