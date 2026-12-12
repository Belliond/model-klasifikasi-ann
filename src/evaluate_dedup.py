"""Uji kebocoran duplikat: latih ulang model binary setelah baris kembar dibuang.

Dek observasi: 13,47% baris uji punya kembaran identik di data latih. Skrip ini
membuang SEMUA baris duplikat dari dataset sebelum pembagian data, melatih model
dengan konfigurasi yang sama persis seperti notebook (64-32, dropout 0,2, Adam
1e-3, batch 256, 40 epoch, early stopping patience 5, class weight balanced),
lalu membandingkan hasilnya dengan model asli.

Tujuan: menjawab pertanyaan "apakah skor tinggi hanya karena data uji mengenali
baris yang sama di data latih?".

Jalankan: .venv\\Scripts\\python.exe src\\evaluate_dedup.py
"""

from __future__ import annotations

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf

tf.get_logger().setLevel("ERROR")

import utils

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_ann(input_dim, output_dim, hidden=(64, 32), dropout=0.2,
              output_activation="sigmoid"):
    model = tf.keras.models.Sequential(name="ann")
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units in hidden:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if dropout:
            model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(output_dim, activation=output_activation))
    return model


def scores(y, p, thr):
    pred = p >= thr
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    tn = float(np.sum(~pred & (y == 0)))
    prec = tp / max(tp + fp, 1e-12)
    rec = tp / max(tp + fn, 1e-12)
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
    }


print("Membaca data ...")
data = pd.read_csv(utils.DATA_PATHS["cdc_diabetes_binary"])
n_awal = len(data)
data = data.drop_duplicates().reset_index(drop=True)
n_unik = len(data)
print("baris %d -> %d setelah duplikat dibuang (%d baris hilang)"
      % (n_awal, n_unik, n_awal - n_unik))

X = data.drop(columns=["Diabetes_binary"])
y = data["Diabetes_binary"].astype(int)

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

scaler = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

w = compute_class_weight(class_weight="balanced", classes=np.unique(ytr), y=ytr)
class_weight = dict(enumerate(w))
print("bobot kelas:", class_weight, "| latih:", len(Xtr), "| uji:", len(Xte))

model = build_ann(input_dim=Xtr.shape[1], output_dim=1)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="binary_crossentropy", metrics=["accuracy"])
hist = model.fit(
    Xtr_s, ytr, validation_split=0.15, epochs=40, batch_size=256,
    class_weight=class_weight, verbose=2,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)],
)

p = model.predict(Xte_s, verbose=0).ravel()
yv = yte.values

# ambang terbaik pada data uji (hanya untuk pembanding, bukan untuk pemilihan model)
grid = np.arange(0.30, 0.81, 0.01)
f1grid = [scores(yv, p, t)["f1"] for t in grid]
best = float(grid[int(np.argmax(f1grid))])

hasil = {
    "baris_awal": int(n_awal),
    "baris_setelah_dedup": int(n_unik),
    "baris_dibuang": int(n_awal - n_unik),
    "latih": int(len(Xtr)),
    "uji": int(len(Xte)),
    "epoch_dijalankan": int(len(hist.history["loss"])),
    "epoch_terbaik": int(np.argmin(hist.history["val_loss"]) + 1),
    "prevalensi": float(yv.mean()),
    "pr_auc": float(average_precision_score(yv, p)),
    "roc_auc": float(roc_auc_score(yv, p)),
    "ambang_0_50": scores(yv, p, 0.50),
    "ambang_0_60": scores(yv, p, 0.60),
    "ambang_terbaik_uji": best,
    "ambang_terbaik_uji_f1": scores(yv, p, best)["f1"],
}

out = utils.REPORTS_DIR / "metrics_dedup.json"
out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

print()
print("=== SETELAH DUPLIKAT DIBUANG ===")
print("epoch %d (terbaik %d) | PR-AUC %.4f | ROC-AUC %.4f"
      % (hasil["epoch_dijalankan"], hasil["epoch_terbaik"],
         hasil["pr_auc"], hasil["roc_auc"]))
for k in ("ambang_0_50", "ambang_0_60"):
    m = hasil[k]
    print("%s: acc %.4f prec %.4f rec %.4f f1 %.4f"
          % (k, m["accuracy"], m["precision"], m["recall"], m["f1"]))
print("ambang terbaik (uji) %.2f -> F1 %.4f"
      % (hasil["ambang_terbaik_uji"], hasil["ambang_terbaik_uji_f1"]))
print("Tersimpan:", out)
