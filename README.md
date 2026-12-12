# Prediksi Persetujuan Pinjaman

Aplikasi Streamlit untuk model terpilih Tugas 4 mata kuliah Sains dan Analisis Data
(Magister Kecerdasan Artifisial, UGM).

- **Model:** HistGradientBoosting, skenario 14 (learning_rate 0,1; max_leaf_nodes 15; 300 pohon),
  dalam pipeline StandardScaler → SMOTENC → model. SMOTENC hanya berlaku saat pelatihan.
- **Kinerja data uji:** ROC-AUC 0,9587; average precision 0,8875; F1 0,7688.
- **Keluaran:** peluang disetujui, kelompok peluang, dan tindakan sesuai rencana deployment:

| Kelompok | Skor | Tindakan |
|---|---|---|
| Peluang tinggi | ≥ 0,8 | Jalur cepat, verifikasi dokumen, 1 hari kerja |
| Peluang sedang | 0,3–0,8 | Tinjauan penuh analis senior, 3 hari kerja |
| Peluang rendah | < 0,3 | Rekomendasi tolak, dikonfirmasi analis dalam 1 hari kerja |

Batas 0,8 dan 0,3 adalah usulan awal dan dapat digeser tanpa melatih ulang model.

> Demo akademik. Model dilatih pada dataset Kaggle sintetis
> [taweilo/loan-approval-classification-data](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data)
> dan tidak untuk keputusan pinjaman sungguhan.

## Berkas

| Berkas | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `praproses.py` | Pengodean input, sama dengan notebook Tugas 4 |
| `model.joblib` | Pipeline terlatih (scikit-learn 1.6.1, imbalanced-learn 0.12.4) |
| `requirements.txt` | Versi pustaka. Harus sama dengan saat model disimpan |

## Menjalankan di komputer

```sh
pip install -r requirements.txt
streamlit run app.py
```
