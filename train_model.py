import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import joblib
import re

def bersihkan_teks(teks):
    # Ubah ke huruf kecil semua
    teks = teks.lower()
    # Hapus link / URL
    teks = re.sub(r'https?://\S+|www\.\S+', '', teks)
    # Hapus tanda baca dan angka (sisakan hanya huruf a-z)
    teks = re.sub(r'[^a-z\s]', '', teks)
    # Hapus spasi berlebih
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

print("Loading dataset...")
data = pd.read_csv('News_Dataset.csv')

print("Cleaning data...")
# Menghapus Missing Value
data = data.dropna(subset=['title', 'text'])

# Hapus duplikat
data = data.drop_duplicates()

# Terapkan ke kolom title dan text
data['title'] = data['title'].apply(bersihkan_teks)
data['text'] = data['text'].apply(bersihkan_teks)

# Gabungkan title dan text
feature = data['title'] + ' ' + data['text']
target = data['label']

# Encoding
print("Vectorizing text...")
vectorizer = CountVectorizer()
feature = vectorizer.fit_transform(feature.astype(str))

# Training -> K-fold cross validation
print("Splitting dataset...")
featureTraining, featureTesting, targetTraining, targetTesting = train_test_split(
    feature,
    target,
    test_size=0.2,
    random_state=42
)

print("Training model...")
naiveBayes = MultinomialNB()
naiveBayes.fit(featureTraining, targetTraining)

# Test accuracy
classification = naiveBayes.predict(featureTesting)
from sklearn.metrics import classification_report
print("Evaluation:")
print(classification_report(targetTesting, classification))

# Save models
print("Saving model and vectorizer...")
joblib.dump(naiveBayes, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("Model successfully saved as model.pkl and vectorizer.pkl!")
