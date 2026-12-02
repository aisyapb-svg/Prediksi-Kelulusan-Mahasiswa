"""
app.py
Aplikasi web Streamlit untuk memprediksi kelulusan tepat waktu.
Model dilatih dengan DATA SINTETIS (bukan data asli mahasiswa).
Jalankan dengan perintah: streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

# 1. Memuat model terbaik dan rentang data latih (sekali saja, lalu disimpan di cache)
@st.cache_resource
def muat_model():
    return joblib.load("model_terbaik.pkl")

@st.cache_data
def rentang_data():
    df = pd.read_csv("dataset_kelulusan.csv")
    return df.min(), df.max()

paket = muat_model()
model, FITUR, nama_model = paket["model"], paket["fitur"], paket["nama"]
mn, mx = rentang_data()   # input dibatasi ke rentang data latih agar model tidak menebak di luar pengalamannya

# 2. Judul halaman
st.set_page_config(page_title="Prediksi Kelulusan Tepat Waktu", page_icon="🎓")
st.title("Prediksi Kelulusan Tepat Waktu")
st.caption(f"Mahasiswa D3 Teknologi Komputer · Model: {nama_model}")
st.info("Model dilatih menggunakan data sintetis (data buatan), "
        "sehingga hasil prediksi bersifat simulasi dan belum diuji pada data asli.")
st.write("Isi data mahasiswa per akhir semester 4, lalu klik **Prediksi**.")

# 3. Form input data mahasiswa (batas min/max mengikuti data latih)
with st.form("form_prediksi"):
    kol1, kol2 = st.columns(2)
    with kol1:
        ipk = st.number_input("IPK", float(mn.ipk), float(mx.ipk), 3.20, step=0.01)
        sks_lulus = st.number_input("SKS lulus", int(mn.sks_lulus), int(mx.sks_lulus), 76)
        mk_mengulang = st.number_input("Mata kuliah mengulang",
                                       int(mn.mk_mengulang), int(mx.mk_mengulang), 0)
        kehadiran = st.slider("Kehadiran (%)", int(mn.kehadiran), int(mx.kehadiran), 90)
    with kol2:
        poin_tak = st.number_input("Poin TAK", int(mn.poin_tak), int(mx.poin_tak), 30)
        skor_inggris = st.number_input("Skor tes bahasa Inggris (0 = belum tes)",
                                       0, int(mx.skor_inggris), 450)
        bekerja = st.radio("Kuliah sambil bekerja?", ["Tidak", "Ya"], horizontal=True)
        pernah_cuti = st.radio("Pernah cuti akademik?", ["Tidak", "Ya"], horizontal=True)
    tombol = st.form_submit_button("Prediksi")

# 4. Proses prediksi saat tombol diklik
if tombol:
    data_baru = pd.DataFrame([{
        "ipk": ipk,
        "sks_lulus": sks_lulus,
        "mk_mengulang": mk_mengulang,
        "kehadiran": kehadiran,
        "poin_tak": poin_tak,
        "skor_inggris": skor_inggris,
        "bekerja": 1 if bekerja == "Ya" else 0,
        "pernah_cuti": 1 if pernah_cuti == "Ya" else 0,
    }])[FITUR]  # urutan kolom harus sama persis dengan saat training

    hasil = model.predict(data_baru)[0]
    peluang = model.predict_proba(data_baru)[0][1]

    if hasil == 1:
        st.success(f"Diprediksi LULUS TEPAT WAKTU (peluang {peluang:.0%})")
    else:
        st.error(f"Diprediksi BERISIKO TIDAK TEPAT WAKTU "
                 f"(peluang tepat waktu {peluang:.0%})")
    st.progress(float(peluang))
