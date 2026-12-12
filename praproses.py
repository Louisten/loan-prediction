"""Pipeline preprocessing model Tugas 4, dipakai bersama oleh app.py dan latih_model.py.

Sama dengan notebook Tugas 4: seluruh preprocessing berada di dalam pipeline
imbalanced-learn, sehingga model menerima data mentah. Modul ini harus dapat
diimpor ketika model.joblib dimuat, karena pipeline menyimpan rujukan ke
buang_tidak_wajar.
"""
import numpy as np
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

RANDOM_STATE = 42
PENDIDIKAN = ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
# Kategori pertama tiap daftar adalah kategori acuan one-hot (drop="first").
RUMAH = ["MORTGAGE", "OTHER", "OWN", "RENT"]
TUJUAN = ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL",
          "PERSONAL", "VENTURE"]

KOLOM_NUMERIK = ["person_age", "person_emp_exp", "loan_amnt",
                 "loan_percent_income", "cb_person_cred_hist_length",
                 "credit_score"]
KOLOM_ORDINAL = ["person_education", "person_gender",
                 "previous_loan_defaults_on_file"]
KOLOM_ONEHOT = ["person_home_ownership", "loan_intent"]
KOLOM_INPUT = (["person_income"] + KOLOM_NUMERIK + KOLOM_ORDINAL + KOLOM_ONEHOT)
JUMLAH_KATEGORI = 11  # 3 ordinal + 3 kepemilikan rumah + 5 tujuan pinjaman


def tidak_wajar(X):
    return ((X.person_age > 100)
            | (X.cb_person_cred_hist_length > X.person_age - 18))


def buang_tidak_wajar(X, y):
    ok = ~tidak_wajar(X)
    return X[ok], y[ok]


def buat_pipeline(model):
    """Pipeline yang sama dengan buat_pipeline() di notebook Tugas 4."""
    pra = ColumnTransformer([
        ("log_pendapatan",
         make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                       StandardScaler()),
         ["person_income"]),
        ("skala", StandardScaler(), KOLOM_NUMERIK),
        ("ordinal", OrdinalEncoder(categories=[PENDIDIKAN, ["female", "male"],
                                               ["No", "Yes"]]), KOLOM_ORDINAL),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore",
                                 sparse_output=False), KOLOM_ONEHOT),
    ], verbose_feature_names_out=False)
    awal = 1 + len(KOLOM_NUMERIK)
    return Pipeline([
        ("bersih", FunctionSampler(func=buang_tidak_wajar, validate=False)),
        ("pra", pra),
        ("smote", SMOTENC(categorical_features=list(range(awal, awal + JUMLAH_KATEGORI)),
                          random_state=RANDOM_STATE)),
        ("model", model),
    ])
