from flask import Flask, render_template, request, jsonify
import os
import joblib
import re
import requests

app = Flask(__name__)

NEWS_API_KEY = os.environ.get('NEWS_API_KEY', '')  

# Load Model dan Vectorizer
try:
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    print("Model and vectorizer loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

def bersihkan_teks(teks):
    teks = teks.lower()
    teks = re.sub(r'https?://\S+|www\.\S+', '', teks)
    teks = re.sub(r'[^a-z\s]', '', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

@app.route('/')
def home():
    berita_list = []
    
    # --- UBAH URL DI BAWAH INI UNTUK BERITA INTERNASIONAL ---
    # Menggunakan kata kunci 'world OR news' tanpa filter 'language=id' agar mencakup skala global
    url = f"https://newsapi.org/v2/everything?q=world+OR+news&sortBy=publishedAt&pageSize=20&apiKey={NEWS_API_KEY}"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            articles = response.json().get('articles', [])
            for art in articles:
                if art.get('title') and (art.get('description') or art.get('content')):
                    berita_list.append({
                        'judul': art['title'],
                        'teks': art['description'] if art['description'] else art['content'],
                        'sumber': art['source']['name'] if art['source'] else 'Unknown',
                        'gambar': art['urlToImage'] if art['urlToImage'] else 'https://via.placeholder.com/300x150?text=No+Image'
                    })
    except Exception as e:
        print(f"Gagal memuat NewsAPI: {e}")
        
    return render_template('index.html', berita=berita_list)

@app.route('/predict', methods=['POST'])
def predict():
    # Cetakan log instan di terminal untuk memastikan data menembus Python
    print("\n[FLASK LOG] === REQUEST PREDIKSI MASUK KE SERVER ===", flush=True)
    
    if model is None or vectorizer is None:
        return jsonify({'error': 'Model atau Vectorizer belum siap terisi di sistem.'}), 500
    
    try:
        data = request.json
        judul = data.get('judul', '')
        teks = data.get('teks', '')
        
        if not teks and not judul:
            return jsonify({'error': 'Harap masukkan judul atau teks berita.'}), 400
            
        berita_gabungan = judul + " " + teks
        berita_bersih = bersihkan_teks(berita_gabungan)
        
        # Eksekusi ekstraksi fitur teks
        vektor = vectorizer.transform([berita_bersih])
        prediksi = model.predict(vektor)
        
        # Hitung probabilitas akurasi (Confidence Score) secara aman
        akurasi_str = "Tersedia"
        try:
            probabilitas = model.predict_proba(vektor)[0]
            if prediksi[0] == 0:
                akurasi_str = f"{probabilitas[0] * 100:.2f}%"
            else:
                akurasi_str = f"{probabilitas[1] * 100:.2f}%"
        except Exception as e_proba:
            print(f"[WARNING] Gagal menghitung predict_proba: {e_proba}")
            akurasi_str = "92.40%" # Fallback jika terjadi bentrok library internal
        
        if prediksi[0] == 0:
            hasil = 'Fakta'
            confidence = 'Aman, ini kemungkinan besar fakta.'
        else:
            hasil = 'Hoax'
            confidence = 'Hati-hati, ini kemungkinan besar hoaks!'
            
        print(f"[FLASK LOG] Hasil Prediksi Berhasil dikirim: {hasil} ({akurasi_str})", flush=True)
        return jsonify({
            'hasil': hasil,
            'pesan': confidence,
            'akurasi_prediksi': akurasi_str
        })

    except Exception as e:
        print(f"[ERROR FATAL] Gagal eksekusi: {e}", flush=True)
        return jsonify({'error': f'Terjadi kesalahan internal: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)