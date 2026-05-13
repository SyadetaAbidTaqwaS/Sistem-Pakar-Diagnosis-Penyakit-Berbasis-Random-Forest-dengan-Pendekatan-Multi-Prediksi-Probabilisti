from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

app = Flask(__name__)

print("[System] Memuat dataset dan melatih AI...")
df = pd.read_csv('Testing.csv')

X = df.drop('prognosa', axis=1)
y = df['prognosa']

features = list(X.columns)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y_encoded)

knowledge_base = {
    'Infeksi jamur':                    'Jaga kebersihan kulit, gunakan bedak antijamur, dan hindari pakaian ketat.',
    'Alergi':                           'Hindari pemicu alergi dan konsumsi antihistamin sesuai anjuran dokter.',
    'GERD':                             'Hindari makanan asam/pedas, jangan tidur segera setelah makan, porsi makan kecil.',
    'Kolestasis kronis':                'Kurangi asupan lemak, konsumsi vitamin larut lemak, dan cek fungsi hati secara rutin.',
    'Reaksi Obat':                      'Hentikan penggunaan obat pemicu segera dan konsultasikan ke dokter.',
    'Penyakit tukak lambung':           'Hindari kafein dan alkohol, konsumsi makanan lunak, hindari stres berlebihan.',
    'AIDS':                             'Patuhi jadwal terapi ARV, jaga sistem imun dengan nutrisi baik dan istirahat cukup.',
    'Diabetes':                         'Pantau kadar gula darah secara rutin, diet rendah gula, dan olahraga teratur.',
    'Gastroenteritis':                  'Cegah dehidrasi dengan oralit, makan makanan hambar (bubur), istirahat cukup.',
    'Asma Bronkial':                    'Hindari polusi/asap rokok, selalu sedia inhaler, dan latihan pernapasan rutin.',
    'Hipertensi':                       'Kurangi konsumsi garam, kelola stres, dan rutin cek tekanan darah.',
    'Migrain':                          'Istirahat di ruangan gelap dan tenang, hindari pemicu seperti cahaya terang atau suara bising.',
    'Spondylosis serviks':              'Lakukan fisioterapi leher, perbaiki postur duduk, gunakan bantal penyangga leher.',
    'Kelumpuhan (pendarahan otak)':     'Rehabilitasi fisik segera dan pemantauan ketat tekanan darah oleh tenaga medis.',
    'Penyakit kuning':                  'Istirahat total, minum banyak air putih, dan hindari makanan berminyak.',
    'Malaria':                          'Konsumsi obat antimalaria sesuai resep dokter dan gunakan kelambu saat tidur.',
    'Cacar air':                        'Jangan menggaruk lenting, gunakan losion kalamin, dan lakukan isolasi mandiri.',
    'demam berdarah':                   'Minum banyak cairan, pantau kadar trombosit secara rutin, istirahat total.',
    'Penyakit tipus':                   'Konsumsi makanan lunak, minum air matang, dan selesaikan dosis antibiotik hingga tuntas.',
    'hepatitis A':                      'Istirahat cukup, hindari alkohol sepenuhnya, dan konsumsi makanan bergizi.',
    'Hepatitis B':                      'Konsultasi ke dokter spesialis penyakit dalam, istirahat, dan pantau fungsi hati berkala.',
    'Hepatitis C':                      'Terapi antivirus sesuai anjuran dokter dan hindari berbagi alat makan/minum pribadi.',
    'Hepatitis D':                      'Perawatan suportif untuk menjaga fungsi hati dan konsultasi medis secara intensif.',
    'Hepatitis E':                      'Penuhi asupan cairan tubuh, istirahat cukup, dan pastikan kebersihan makanan.',
    'Hepatitis alkoholik':              'Berhenti konsumsi alkohol sepenuhnya dan terapkan diet tinggi protein dan kalori.',
    'TBC':                              'Minum obat TBC secara rutin selama 6 bulan tanpa terputus dan gunakan masker.',
    'Flu biasa':                        'Minum air hangat, konsumsi vitamin C, dan istirahat yang cukup.',
    'Radang paru-paru':                 'Konsumsi antibiotik jika diresepkan dokter, lakukan terapi uap, dan pantau saturasi oksigen.',
    'Wasir dimorfik (tumpukan)':        'Konsumsi makanan berserat tinggi, minum banyak air, hindari mengejan terlalu keras.',
    'Serangan jantung':                 'Segera pergi ke IGD/layanan darurat terdekat, jangan banyak bergerak.',
    'Pembuluh mekar':                   'Gunakan stoking kompresi, hindari berdiri terlalu lama, angkat kaki saat berbaring.',
    'Hipotiroidisme':                   'Terapi penggantian hormon tiroid sesuai resep dokter secara rutin dan teratur.',
    'Hipertiroidisme':                  'Konsumsi obat antitiroid dan lakukan kontrol rutin ke dokter spesialis endokrin.',
    'Hipoglikemia':                     'Konsumsi karbohidrat cepat serap seperti permen atau jus, lalu pantau kadar gula darah.',
    'Osteoartritis':                    'Olahraga ringan seperti renang, kompres hangat/dingin pada sendi, jaga berat badan ideal.',
    'Radang sendi':                     'Latihan gerak sendi rutin, konsumsi makanan anti-inflamasi, hindari paparan udara dingin.',
    '(vertigo) Vertigo Posisi Paroymsal': 'Lakukan manuver Epley, hindari gerakan kepala yang mendadak, perbanyak istirahat.',
    'Jerawat':                          'Bersihkan wajah secara rutin, hindari memencet jerawat, gunakan obat totol jerawat.',
    'Infeksi saluran kemih':            'Minum banyak air putih, jangan menahan kencing, dan jaga kebersihan area intim.',
    'Psoriasis':                        'Gunakan pelembap kulit secara rutin, hindari stres sebagai pemicu, lakukan terapi sinar jika perlu.',
    'Impetigo':                         'Bersihkan luka dengan air dan sabun, gunakan salep antibiotik, jangan berbagi handuk.',
}

@app.route('/')
def home():
    return render_template('index.html', symptoms=features)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    user_symptoms = data.get('symptoms', [])
    if not user_symptoms:
        return jsonify({'error': 'Tidak ada gejala yang dipilih'})

    input_vector = np.zeros(len(features))
    gejala_valid = []
    for s in user_symptoms:
        if s in features:
            idx = features.index(s)
            input_vector[idx] = 1
            gejala_valid.append(s)

    input_df = pd.DataFrame([input_vector], columns=features)

    # Ambil probabilitas untuk semua kelas
    proba = model.predict_proba(input_df)[0]

    # Ambil top 3 indeks berdasarkan probabilitas tertinggi
    top_n = 3
    top_indices = np.argsort(proba)[::-1][:top_n]

    hasil = []
    for i, idx in enumerate(top_indices):
        prob_val = proba[idx]
        # Hanya tampilkan jika probabilitas > 0
        if prob_val <= 0:
            continue
        disease = encoder.inverse_transform([idx])[0]
        saran = knowledge_base.get(disease, 'Segera konsultasikan ke dokter untuk penanganan lebih lanjut.')
        hasil.append({
            'rank': i + 1,
            'penyakit': disease,
            'probabilitas': round(float(prob_val) * 100, 1),
            'saran': saran
        })

    return jsonify({
        'gejala': gejala_valid,
        'hasil': hasil
    })

if __name__ == '__main__':
    app.run(debug=True)
