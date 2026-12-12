"""Demo prediksi persetujuan pinjaman, model terpilih Tugas 4 (skenario 14).

Lokal:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import praproses  # noqa: F401  dibutuhkan saat model.joblib dimuat
from praproses import PENDIDIKAN, RUMAH, TUJUAN

# Kelompok peluang dan tindakan sesuai rencana deployment (usulan awal).
KELOMPOK = [
    (0.8, "Tinggi", st.success,
     "Jalur cepat: analis hanya memverifikasi dokumen, keputusan dalam 1 hari kerja."),
    (0.3, "Sedang", st.warning,
     "Tinjauan penuh: analis senior menilai ulang dalam 3 hari kerja, meminta "
     "dokumen atau wawancara tambahan bila perlu."),
    (0.0, "Rendah", st.error,
     "Rekomendasi tolak: wajib dikonfirmasi analis dalam 1 hari kerja; pemohon "
     "menerima alasan utama dan saran."),
]


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))


st.set_page_config(page_title="Prediksi Persetujuan Pinjaman", page_icon="🏦")
st.title("Prediksi Persetujuan Pinjaman")
st.write("HistGradientBoosting (skenario 14) dari Tugas 4 Sains dan Analisis Data, "
         "UGM. ROC-AUC data uji 0,9587.")
st.caption("Demo akademik. Model dilatih pada dataset Kaggle sintetis dan tidak "
           "untuk keputusan pinjaman sungguhan.")

with st.form("pemohon"):
    kiri, kanan = st.columns(2)
    usia = kiri.number_input("Usia (tahun)", 20, 100, 30)
    gender = kiri.radio("Jenis kelamin", ["female", "male"], horizontal=True,
                        format_func={"female": "Perempuan", "male": "Laki-laki"}.get)
    pendidikan = kiri.selectbox("Pendidikan", PENDIDIKAN, index=2)
    pendapatan = kiri.number_input("Pendapatan per tahun (USD)", 1.0, value=60000.0, step=1000.0)
    pengalaman = kiri.number_input("Pengalaman kerja (tahun)", 0, 80, 5)
    rumah = kiri.selectbox("Status tempat tinggal", RUMAH, index=3)
    jumlah = kanan.number_input("Jumlah pinjaman (USD)", 500.0, 35000.0, 10000.0, step=500.0)
    tujuan = kanan.selectbox("Tujuan pinjaman", TUJUAN, index=4)
    riwayat = kanan.number_input("Panjang riwayat kredit (tahun)", 0, 80, 5)
    skor = kanan.slider("Skor kredit", 390, 850, 650)
    gagal_bayar = kanan.radio("Pernah gagal bayar sebelumnya", ["No", "Yes"], horizontal=True,
                              format_func={"No": "Tidak", "Yes": "Ya"}.get)
    kirim = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

if kirim:
    if riwayat > usia - 18:
        st.error("Panjang riwayat kredit tidak boleh lebih dari usia dikurangi 18.")
        st.stop()
    mentah = pd.DataFrame([{
        "person_age": usia, "person_gender": gender,
        "person_education": pendidikan, "person_income": pendapatan,
        "person_emp_exp": pengalaman, "person_home_ownership": rumah,
        "loan_amnt": jumlah, "loan_intent": tujuan,
        "loan_percent_income": round(jumlah / pendapatan, 2),
        "cb_person_cred_hist_length": riwayat, "credit_score": skor,
        "previous_loan_defaults_on_file": gagal_bayar,
    }])
    model = muat_model()
    p = float(model["pipa"].predict_proba(mentah[model["kolom"]])[0, 1])
    _, nama, kotak, tindakan = next(k for k in KELOMPOK if p >= k[0])

    a, b, c = st.columns(3)
    a.metric("Peluang disetujui", f"{p:.1%}".replace(".", ","))
    b.metric("Kelompok peluang", nama)
    c.metric("Ambang 0,5", "Disetujui" if p >= 0.5 else "Ditolak")
    kotak(f"**Tindakan:** {tindakan}")
    st.caption(f"Rasio pinjaman terhadap pendapatan: "
               f"{mentah.loan_percent_income[0]:.2f}".replace(".", ",")
               + ". Batas kelompok 0,8 dan 0,3 adalah usulan awal.")
