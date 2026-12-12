"""Evaluasi tambahan yang belum ada di notebook.

Mengisi celah metodologis:
  1. PR-AUC (average precision) + lift terhadap prevalensi
  2. Interval kepercayaan 95% (bootstrap) untuk semua metrik utama
  3. Metrik per kelas (7 kelas Dry Bean, 2 kelas Diabetes)
  4. Model pembanding: regresi logistik, pohon keputusan, gradient boosting
  5. Kebocoran duplikat: baris uji yang punya kembaran identik di data latih
  6. Kalibrasi probabilitas (Brier, ECE) dan stabilitas ambang 0,60 vs 0,67

Memakai model & scaler yang sudah tersimpan, jadi tidak ada pelatihan ulang
untuk model utama. Hasil ditulis ke output/reports/metrics_extra.json.

Jalankan: .venv\\Scripts\\python.exe src\\evaluate_extra.py
"""

from __future__ import annotations

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

import tensorflow as tf

tf.get_logger().setLevel("ERROR")

import utils

SEED = 42
B = 1000  # jumlah resampel bootstrap
rng = np.random.default_rng(SEED)

OUT = utils.REPORTS_DIR / "metrics_extra.json"


# ---------------------------------------------------------------- utilitas
def ci(values, lo=2.5, hi=97.5):
    return [float(np.percentile(values, lo)), float(np.percentile(values, hi))]


def binary_scores(y, p, thr):
    """Akurasi, precision, recall, F1 untuk satu ambang, dihitung vektor."""
    pred = p >= thr
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    tn = float(np.sum(~pred & (y == 0)))
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1e-12)
    rec = tp / max(tp + fn, 1e-12)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def boot_binary(y, p, thr, reps=B):
    out = {"accuracy": [], "precision": [], "recall": [], "f1": []}
    n = len(y)
    for _ in range(reps):
        k = rng.integers(0, n, n)
        s = binary_scores(y[k], p[k], thr)
        for key in out:
            out[key].append(s[key])
    return {k: ci(v) for k, v in out.items()}


def boot_ap(y, p, reps=300):
    vals = [average_precision_score(y[k], p[k])
            for k in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    return ci(vals)


def boot_multi(y, proba, reps=B):
    pred = proba.argmax(1)
    accs, f1s = [], []
    n = len(y)
    for _ in range(reps):
        k = rng.integers(0, n, n)
        accs.append(float((pred[k] == y[k]).mean()))
        f1s.append(f1_score(y[k], pred[k], average="macro", zero_division=0))
    return {"accuracy": ci(accs), "f1_macro": ci(f1s)}


def ece(y, p, bins=10):
    """Expected calibration error: selisih rata-rata keyakinan vs akurasi nyata."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def dup_overlap(Xtr, Xte):
    """Persentase baris uji yang fitur-fiturnya identik dengan baris latih."""
    h_tr = set(pd.util.hash_pandas_object(Xtr, index=False).tolist())
    n_dup = int(pd.util.hash_pandas_object(Xte, index=False).isin(h_tr).sum())
    return n_dup, len(Xte)


# ---------------------------------------------------------------- data
print("Menyiapkan data ...")

d_bin = pd.read_csv(utils.DATA_PATHS["cdc_diabetes_binary"])
Xb, yb = d_bin.drop(columns=["Diabetes_binary"]), d_bin["Diabetes_binary"].astype(int)
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
    Xb, yb, test_size=0.2, random_state=SEED, stratify=yb)

d_mul = pd.read_excel(utils.DATA_PATHS["dry_bean"])
Xm, ym_raw = d_mul.drop(columns=["Class"]), d_mul["Class"]
le = LabelEncoder().fit(ym_raw)
ym = le.transform(ym_raw)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(
    Xm, ym, test_size=0.2, random_state=SEED, stratify=ym)

scaler_b = joblib.load(utils.MODELS_DIR / "scaler_binary.pkl")
scaler_m = joblib.load(utils.MODELS_DIR / "scaler_multi.pkl")
Xb_te_s = scaler_b.transform(Xb_te)
Xm_te_s = scaler_m.transform(Xm_te)

model_b = tf.keras.models.load_model(utils.MODELS_DIR / "ann_binary.keras")
model_m = tf.keras.models.load_model(utils.MODELS_DIR / "ann_multi.keras")

pb = model_b.predict(Xb_te_s, verbose=0).ravel()
pm = model_m.predict(Xm_te_s, verbose=0)

# ---------------------------------------------------------------- 1-3. metrik utama
print("Bootstrap metrik utama ...")

prev = float(yb_te.mean())
ap_b = float(average_precision_score(yb_te, pb))
roc_b = float(roc_auc_score(yb_te, pb))
s60 = binary_scores(yb_te.values, pb, 0.60)
s50 = binary_scores(yb_te.values, pb, 0.50)

binary = {
    "prevalensi": prev,
    "mayoritas_accuracy": float(max(prev, 1 - prev)),
    "pr_auc": ap_b,
    "pr_auc_ci": boot_ap(yb_te.values, pb),
    "roc_auc": roc_b,
    "ambang": {
        "0.50": {**{k: float(v) for k, v in s50.items()},
                 "ci": boot_binary(yb_te.values, pb, 0.50)},
        "0.60": {**{k: float(v) for k, v in s60.items()},
                 "ci": boot_binary(yb_te.values, pb, 0.60)},
        "0.65": {**{k: float(v) for k, v in binary_scores(yb_te.values, pb, 0.65).items()},
                 "ci": boot_binary(yb_te.values, pb, 0.65)},
    },
    "lift_precision_0_60": float(s60["precision"] / prev),
    "brier": float(brier_score_loss(yb_te, pb)),
    "ece": ece(yb_te.values, pb),
    "n_uji": int(len(yb_te)),
}
binary["npenderita"] = int(yb_te.sum())
binary["terdeteksi"] = int(((pb >= 0.60) & (yb_te.values == 1)).sum())
binary["terlewat"] = binary["npenderita"] - binary["terdeteksi"]
binary["alarm_palsu"] = int(((pb >= 0.60) & (yb_te.values == 0)).sum())

p_m, r_m, f_m, sup = precision_recall_fscore_support(
    ym_te, pm.argmax(1), labels=range(len(le.classes_)), zero_division=0)
per_class = [{"kelas": str(c), "precision": float(p_m[i]), "recall": float(r_m[i]),
              "f1": float(f_m[i]), "n_uji": int(sup[i])}
             for i, c in enumerate(le.classes_)]

multi = {
    "accuracy": float((pm.argmax(1) == ym_te).mean()),
    "f1_macro": float(f1_score(ym_te, pm.argmax(1), average="macro")),
    "pr_auc_macro": float(average_precision_score(ym_te, pm, average="macro")),
    "roc_auc_ovr": float(roc_auc_score(ym_te, pm, multi_class="ovr", average="macro")),
    "ci": boot_multi(ym_te, pm),
    "per_kelas": per_class,
    "n_uji": int(len(ym_te)),
}

# ---------------------------------------------------------------- 4. pembanding
print("Melatih model pembanding (logistik, pohon, gradient boosting) ...")


def compare_binary():
    rows = [{"model": "ANN (ambang 0,50)", "keluarga": "ANN",
             **{k: float(v) for k, v in s50.items()},
             "pr_auc": ap_b, "roc_auc": roc_b},
            {"model": "ANN (ambang 0,60)", "keluarga": "ANN",
             **{k: float(v) for k, v in s60.items()},
             "pr_auc": ap_b, "roc_auc": roc_b}]

    defs = [
        ("Regresi logistik", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Pohon keputusan (max_depth=10)",
         DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=SEED)),
        ("Gradient boosting (HistGB)",
         HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                        random_state=SEED)),
    ]
    for name, mdl in defs:
        mdl.fit(scaler_b.transform(Xb_tr), yb_tr)
        p = mdl.predict_proba(scaler_b.transform(Xb_te))[:, 1]
        rows.append({"model": name, "keluarga": "pembanding",
                     **{k: float(v) for k, v in binary_scores(yb_te.values, p, 0.50).items()},
                     "pr_auc": float(average_precision_score(yb_te, p)),
                     "roc_auc": float(roc_auc_score(yb_te, p))})
    return rows


def compare_multi():
    rows = [{"model": "ANN (64-32)", "keluarga": "ANN",
             "accuracy": multi["accuracy"], "f1_macro": multi["f1_macro"],
             "pr_auc": multi["pr_auc_macro"], "roc_auc": multi["roc_auc_ovr"]}]

    defs = [
        ("Regresi logistik",
         LogisticRegression(max_iter=1000)),
        ("Pohon keputusan (max_depth=10)",
         DecisionTreeClassifier(max_depth=10, random_state=SEED)),
        ("Gradient boosting (HistGB)",
         HistGradientBoostingClassifier(max_iter=200, random_state=SEED)),
    ]
    for name, mdl in defs:
        mdl.fit(scaler_m.transform(Xm_tr), ym_tr)
        pmx = mdl.predict(scaler_m.transform(Xm_te))
        proba = mdl.predict_proba(scaler_m.transform(Xm_te))
        rows.append({
            "model": name, "keluarga": "pembanding",
            "accuracy": float((pmx == ym_te).mean()),
            "f1_macro": float(f1_score(ym_te, pmx, average="macro")),
            "pr_auc": float(average_precision_score(ym_te, proba, average="macro")),
            "roc_auc": float(roc_auc_score(ym_te, proba, multi_class="ovr", average="macro")),
        })
    return rows


pembanding_bin = compare_binary()
pembanding_mul = compare_multi()

# ---------------------------------------------------------------- 5. duplikat
print("Menghitung tumpang tindih duplikat ...")
dup_b, n_b = dup_overlap(Xb_tr, Xb_te)
dup_m, n_m = dup_overlap(Xm_tr, Xm_te)

duplikat = {
    "binary": {"baris_uji_duplikat": dup_b, "total_uji": int(n_b),
               "persen": float(dup_b / n_b * 100),
               "duplikat_di_seluruh_data": int(d_bin.duplicated().sum())},
    "multi": {"baris_uji_duplikat": dup_m, "total_uji": int(n_m),
              "persen": float(dup_m / n_m * 100),
              "duplikat_di_seluruh_data": int(d_mul.duplicated().sum())},
}

# ---------------------------------------------------------------- 6. kalibrasi
print("Kalibrasi Platt scaling pada data validasi ...")
n_val = int(len(Xb_tr) * 0.15)
X_val = scaler_b.transform(Xb_tr.tail(n_val))
y_val = yb_tr.tail(n_val).values
p_val = model_b.predict(X_val, verbose=0).ravel()

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
platt = LogisticRegression().fit(logit(p_val).reshape(-1, 1), y_val)
p_cal = platt.predict_proba(logit(pb).reshape(-1, 1))[:, 1]

kalibrasi = {
    "brier_sebelum": float(brier_score_loss(yb_te, pb)),
    "brier_sesudah": float(brier_score_loss(yb_te, p_cal)),
    "ece_sebelum": ece(yb_te.values, pb),
    "ece_sesudah": ece(yb_te.values, p_cal),
    "rata_probabilitas": float(pb.mean()),
    "rasio_aktual": float(yb_te.mean()),
}
# nilai probabilitas terkalibrasi pada titik potong 0,60 versi belum terkalibrasi
kalibrasi["ambang_setara_0_60"] = float(np.quantile(p_cal, float((pb < 0.60).mean())))

result = {
    "binary": binary,
    "multi": multi,
    "pembanding_binary": pembanding_bin,
    "pembanding_multi": pembanding_mul,
    "duplikat": duplikat,
    "kalibrasi": kalibrasi,
}
OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

# ---------------------------------------------------------------- ringkasan
print()
print("=== BINARY (diabetes) ===")
print("prevalensi %.4f | mayoritas %.4f" % (prev, binary["mayoritas_accuracy"]))
print("PR-AUC %.4f  CI [%.4f, %.4f]" % (
    ap_b, binary["pr_auc_ci"][0], binary["pr_auc_ci"][1]))
for th in ("0.50", "0.60", "0.65"):
    m = binary["ambang"][th]
    print("%s: acc %.4f [%.4f,%.4f] | prec %.4f [%.4f,%.4f] | rec %.4f [%.4f,%.4f] | f1 %.4f [%.4f,%.4f]" % (
        th, m["accuracy"], *m["ci"]["accuracy"], m["precision"], *m["ci"]["precision"],
        m["recall"], *m["ci"]["recall"], m["f1"], *m["ci"]["f1"]))
print("lift precision @0,60 = %.2fx | Brier %.4f | ECE %.4f" % (
    binary["lift_precision_0_60"], binary["brier"], binary["ece"]))
print("penderita %d | terdeteksi %d | terlewat %d | alarm palsu %d" % (
    binary["npenderita"], binary["terdeteksi"], binary["terlewat"], binary["alarm_palsu"]))

print()
print("=== MULTI (dry bean) ===")
print("acc %.4f CI [%.4f,%.4f] | F1 macro %.4f CI [%.4f,%.4f] | PR-AUC %.4f | ROC %.4f" % (
    multi["accuracy"], *multi["ci"]["accuracy"], multi["f1_macro"],
    *multi["ci"]["f1_macro"], multi["pr_auc_macro"], multi["roc_auc_ovr"]))
for row in per_class:
    print("  %-9s n=%4d  P=%.4f  R=%.4f  F1=%.4f" % (
        row["kelas"], row["n_uji"], row["precision"], row["recall"], row["f1"]))

print()
print("=== PEMBANDING BINARY ===")
for r in pembanding_bin:
    print("  %-32s acc %.4f prec %.4f rec %.4f f1 %.4f | AP %.4f | ROC %.4f" % (
        r["model"], r["accuracy"], r["precision"], r["recall"], r["f1"],
        r["pr_auc"], r["roc_auc"]))
print("=== PEMBANDING MULTI ===")
for r in pembanding_mul:
    print("  %-32s acc %.4f f1 %.4f | AP %.4f | ROC %.4f" % (
        r["model"], r["accuracy"], r["f1_macro"], r["pr_auc"], r["roc_auc"]))

print()
print("=== DUPLIKAT ===")
print("binary : %d dari %d baris uji (%.2f%%) punya kembaran di latih; duplikat total %d" % (
    dup_b, n_b, dup_b / n_b * 100, duplikat["binary"]["duplikat_di_seluruh_data"]))
print("multi  : %d dari %d baris uji (%.2f%%) punya kembaran di latih; duplikat total %d" % (
    dup_m, n_m, dup_m / n_m * 100, duplikat["multi"]["duplikat_di_seluruh_data"]))

print()
print("=== KALIBRASI ===")
print("Brier %.4f -> %.4f | ECE %.4f -> %.4f" % (
    kalibrasi["brier_sebelum"], kalibrasi["brier_sesudah"],
    kalibrasi["ece_sebelum"], kalibrasi["ece_sesudah"]))
print("rata probabilitas %.4f vs aktual %.4f" % (
    kalibrasi["rata_probabilitas"], kalibrasi["rasio_aktual"]))
print()
print("Tersimpan:", OUT)
