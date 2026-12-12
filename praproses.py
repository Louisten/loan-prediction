"""Pengodean input, dipakai bersama oleh app.py dan latih_model.py."""
import numpy as np

PENDIDIKAN = {"High School": 0, "Associate": 1, "Bachelor": 2, "Master": 3,
              "Doctorate": 4}
# Kategori pertama tiap daftar adalah kategori acuan (drop_first=True).
RUMAH = ["MORTGAGE", "OTHER", "OWN", "RENT"]
TUJUAN = ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL",
          "PERSONAL", "VENTURE"]


def siapkan(df):
    """Pengodean yang sama dengan Tugas 2 dan notebook Tugas 4.

    Dummy dibuat dari daftar kategori tetap, bukan pd.get_dummies, agar satu
    baris input tetap menghasilkan semua kolom dengan urutan yang sama.
    """
    df = df.copy()
    df["person_income_log"] = np.log1p(df.person_income)
    df["person_education_enc"] = df.person_education.map(PENDIDIKAN)
    df["person_gender_enc"] = (df.person_gender == "male").astype(int)
    df["previous_defaults_enc"] = (
        df.previous_loan_defaults_on_file == "Yes").astype(int)
    for v in RUMAH[1:]:
        df[f"home_{v}"] = (df.person_home_ownership == v).astype(int)
    for v in TUJUAN[1:]:
        df[f"intent_{v}"] = (df.loan_intent == v).astype(int)
    return df.drop(columns=["person_education", "person_gender",
                            "previous_loan_defaults_on_file", "person_income",
                            "person_home_ownership", "loan_intent"])
