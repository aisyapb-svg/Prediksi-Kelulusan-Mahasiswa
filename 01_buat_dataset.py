"""
01_buat_dataset.py
Membuat dataset sintetis mahasiswa D3 untuk memprediksi kelulusan tepat waktu.
Data diambil pada akhir semester 4 (sebagai sistem peringatan dini).
"""
import numpy as np
import pandas as pd

# 1. Pengaturan awal
JUMLAH_DATA = 1000
rng = np.random.default_rng(42)  # seed 42 agar hasil selalu sama setiap dijalankan

# 2. Membuat atribut (fitur) mahasiswa
ipk = np.clip(rng.normal(3.20, 0.40, JUMLAH_DATA), 2.00, 4.00).round(2)

# mahasiswa dengan IPK rendah cenderung lebih banyak mengulang mata kuliah
mk_mengulang = np.clip(rng.poisson(np.maximum(0, 3.3 - ipk) * 3), 0, 8)

# normalnya sekitar 74-76 SKS di akhir semester 4 (111 SKS / 6 semester)
sks_lulus = np.clip(76 - mk_mengulang * 3 + rng.normal(0, 4, JUMLAH_DATA), 40, 84).round().astype(int)

kehadiran = np.clip(rng.normal(88, 7, JUMLAH_DATA) + (ipk - 3.2) * 10, 50, 100).round(1)

poin_tak = np.clip(rng.poisson(30, JUMLAH_DATA), 0, 80)

# 25% mahasiswa belum ikut tes bahasa Inggris -> skor 0
sudah_tes = rng.random(JUMLAH_DATA) > 0.25
skor_inggris = np.where(sudah_tes, np.clip(rng.normal(460, 50, JUMLAH_DATA), 300, 677), 0).round().astype(int)

bekerja = rng.binomial(1, 0.25, JUMLAH_DATA)   # 1 = kuliah sambil bekerja
pernah_cuti = rng.binomial(1, 0.06, JUMLAH_DATA)  # 1 = pernah cuti akademik

# 3. Membuat label (target) dengan aturan + unsur acak
skor_inggris_efektif = np.where(skor_inggris > 0, skor_inggris - 450, -60)
z = (-0.5
     + 2.2 * (ipk - 3.0)
     + 0.12 * (sks_lulus - 70)
     - 0.35 * mk_mengulang
     + 0.03 * (kehadiran - 85)
     + 0.03 * (poin_tak - 30)
     + 0.006 * skor_inggris_efektif
     - 0.6 * bekerja
     - 2.5 * pernah_cuti)
peluang = 1 / (1 + np.exp(-z))                    # fungsi sigmoid -> peluang 0 sampai 1
lulus_tepat_waktu = rng.binomial(1, peluang)      # 1 = tepat waktu, 0 = tidak

# 4. Menyusun DataFrame dan menyimpan ke CSV
df = pd.DataFrame({
    "ipk": ipk,
    "sks_lulus": sks_lulus,
    "mk_mengulang": mk_mengulang,
    "kehadiran": kehadiran,
    "poin_tak": poin_tak,
    "skor_inggris": skor_inggris,
    "bekerja": bekerja,
    "pernah_cuti": pernah_cuti,
    "lulus_tepat_waktu": lulus_tepat_waktu,
})
df.to_csv("dataset_kelulusan.csv", index=False)

print("Dataset berhasil dibuat:", df.shape)
print(df.head())
print("\nDistribusi label:")
print(df["lulus_tepat_waktu"].value_counts())
