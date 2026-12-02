"""
02_perbandingan_model.py
Melatih dan membandingkan 4 algoritma klasifikasi, lalu menyimpan model terbaik.
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# 1. Membaca dataset
df = pd.read_csv("dataset_kelulusan.csv")
FITUR = ["ipk", "sks_lulus", "mk_mengulang", "kehadiran",
         "poin_tak", "skor_inggris", "bekerja", "pernah_cuti"]
X = df[FITUR]                  # fitur (input)
y = df["lulus_tepat_waktu"]    # label (output yang ditebak)

# 2. Membagi data latih 80% dan data uji 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Menyiapkan 4 algoritma
model_list = {
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
try:
    from xgboost import XGBClassifier
    model_list["XGBoost"] = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        eval_metric="logloss", random_state=42)
except ImportError:
    print("PERINGATAN: xgboost belum terpasang (pip install xgboost). XGBoost dilewati.\n")

# 4. Melatih, menguji, dan mencatat hasil setiap model
hasil = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for nama, model in model_list.items():
    model.fit(X_train, y_train)          # proses belajar (training)
    y_pred = model.predict(X_test)       # menebak data uji

    hasil.append({
        "Model": nama,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "CV F1 (5-fold)": cross_val_score(model, X, y, cv=cv, scoring="f1").mean(),
    })
    print(f"=== {nama} ===")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred,
          target_names=["Tidak tepat waktu", "Tepat waktu"]))

# 5. Tabel perbandingan, diurutkan dari F1-Score tertinggi
tabel = pd.DataFrame(hasil).sort_values("F1-Score", ascending=False).round(4)
print(tabel.to_string(index=False))
tabel.to_csv("hasil_perbandingan.csv", index=False)

# 6. Menyimpan model terbaik untuk dipakai Streamlit
nama_terbaik = tabel.iloc[0]["Model"]
joblib.dump({"model": model_list[nama_terbaik], "fitur": FITUR, "nama": nama_terbaik},
            "model_terbaik.pkl")
print(f"\nModel terbaik: {nama_terbaik} -> disimpan ke model_terbaik.pkl")
