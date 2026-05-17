# 📰 Aplikasi Pendeteksi Berita Hoaks & Fakta (Skala Internasional)

Sebuah aplikasi berasaskan web untuk mengesan kesahihan berita sama ada bersifat **Fakta** atau **Hoaks** menggunakan pendekatan **Machine Learning**. Projek ini dibangunkan untuk memenuhi keperluan tugasan kumpulan (*tubes*) bagi kursus **Pembelajaran Mesin (Machine Learning) Semester 6**.

Aplikasi ini menyepadukan **NewsAPI** untuk memaparkan berita antarabangsa terkini secara masa nyata (*real-time*). Pengguna boleh memilih berita daripada grid yang disediakan untuk dianalisis secara automatik oleh model klasifikasi.

---

## 🚀 Ciri-Ciri Utama Aplikasi

- **Analisis Teks Pintar**: Mengesan kesahihan teks berita (Judul & Isi Kandungan) secara automatik.
- **Skor Keyakinan Model (*Confidence Score*)**: Menampilkan peratusan kebarangkalian ketepatan hasil ramalan model bagi setiap artikel yang diuji.
- **Integrasi Grid Berita Antarabangsa**: Memaparkan 20 berita global terkini daripada NewsAPI secara automatik pada halaman utama.
- **Deteksi Automatik Sekali Klik**: Pengguna hanya perlu klik pada mana-mana kad berita untuk mengisi borang analisis dan memulakan ramalan secara automatik.
- **Antarmuka Moden (UI/UX)**: Rekabentuk responsif bertemakan *Dark Mode* dengan kesan visual *Glassmorphism* dan animasi yang lancar.

---

## 🧠 Metodologi & Seni Bina Sistem

### 1. Model Pembelajaran Mesin (Machine Learning)
Aplikasi ini menggunakan algoritma **Naive Bayes**, secara khususnya **`MultinomialNB`** daripada pustaka `scikit-learn`. Pilihan ini dibuat kerana Naive Bayes terbukti sangat efisien, pantas, dan mempunyai ketepatan yang tinggi dalam tugasan klasifikasi teks (*Natural Language Processing*) serta analisis sentimen.

### 2. Pengekstrakan Fitur (*Feature Extraction*)
Teks mentah ditukar kepada bentuk vektor berangka (*numerical vector*) menggunakan **`TfidfVectorizer`** (Term Frequency-Inverse Document Frequency) untuk menilai kepentingan sesuatu kata kunci dalam keseluruhan korpus data.

### 3. Pembersihan Teks (*Text Preprocessing*)
Sebelum teks dihantar ke model, fungsi `bersihkan_teks()` akan menjalankan proses:
- Menukar semua huruf kepada huruf kecil (*Case Folding*).
- Menghapuskan URL, pautan laman web, tanda baca, simbol, dan angka.
- Menghapuskan ruang kosong yang berlebihan (*Whitespace Removal*).

---

## 📂 Struktur Folder Projek

```text
tugasKel/
│
├── app.py                  # Fail utama backend Flask (Routing & Logik API)
├── model.pkl               # Model MultinomialNB yang telah dilatih (Trained Model)
├── vectorizer.pkl          # Objek TfidfVectorizer yang telah dilatih
├── requirements.txt        # Senarai pustaka/dependencies Python
│
├── templates/
│   └── index.html          # Halaman utama aplikasi (HTML + JavaScript Ajax)
│
└── static/
    └── style.css           # Fail penggayaan UI (CSS Grid & Custom Variables)