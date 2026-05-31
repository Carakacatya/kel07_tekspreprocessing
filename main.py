import pandas as pd
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from stopword import STOPWORD_LIST
from normalisasi import KAMUS_NORMALISASI
import os

#Load Data
df = pd.read_excel("indonesian recipes all.xlsx")
print("Data awal:", df.shape)
print("Kolom:", df.columns.tolist())

#Fungsi Text Preprocessing

def case_folding(text):
    """1. Case Folding: ubah semua huruf ke lowercase"""
    return str(text).lower()

def normalisasi(text):
    """2. Normalisasi: ganti kata tidak standar"""
    for kata_asal, kata_baku in KAMUS_NORMALISASI.items():
        text = text.replace(kata_asal, kata_baku)
    return text

def tokenizing(text):
    """3. Tokenizing: pisah teks jadi list kata"""
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    return tokens

def filtering(tokens):
    """4. Filtering/Stopword Removal"""
    return [t for t in tokens if t not in STOPWORD_LIST and len(t) > 2]

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def stemming(tokens):
    """5. Stemming: ubah kata ke bentuk dasar"""
    return [stemmer.stem(t) for t in tokens]

def full_preprocessing(text):
    text = case_folding(text)
    text = normalisasi(text)
    tokens = tokenizing(text)
    tokens = filtering(tokens)
    tokens = stemming(tokens)
    return tokens

# ── Terapkan ke Kolom 'bahan' ──────────────────────────
print("\nMemproses data... (sabar, 9000+ baris butuh beberapa menit)")

df['bahan_processed'] = df['bahan'].apply(full_preprocessing)

# ── Tampilkan Sebelum & Sesudah ────────────────────────
print("\n=== CONTOH HASIL SEBELUM & SESUDAH PREPROCESSING ===")
for i in range(3):
    print(f"\n[{i+1}] Judul : {df['judul'][i]}")
    print(f"  SEBELUM  : {str(df['bahan'][i])[:120]}...")
    print(f"  SESUDAH  : {df['bahan_processed'][i][:10]}")

# ── Pengelompokan Berdasarkan Asal Daerah ──────────────
print("\n=== PENGELOMPOKAN BERDASARKAN ASAL DAERAH ===")
grouped = df.groupby('asal')['judul'].count().reset_index()
grouped.columns = ['Daerah', 'Jumlah Makanan']
print(grouped.to_string(index=False))

# ── Simpan Output ──────────────────────────────────────
os.makedirs("output", exist_ok=True)
df[['judul', 'asal', 'bahan', 'bahan_processed']].to_excel(
    "output/hasil_preprocessing.xlsx", index=False
)
print("\n✅ Hasil disimpan ke output/hasil_preprocessing.xlsx")