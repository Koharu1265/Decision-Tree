# Decision-Tree
*Decision Tree*  
_Data Mining · Machine Learning_  

Metode klasifikasi berbasis pohon yang mengubah data mentah menjadi keputusan yang mudah dibaca manusia.

*Penulis:*  
Sandi Bagus Krisna · 241011402213  
M. Naufal Dzakwan · 241011401351  
Rahmat Hidayatullah Maulana · 241011401341  
Bintang Sherly Indana · 241011401339  
Muh Richard Tei Julianto · 241011403031  

Video Presentasi : https://youtu.be/MVC2Wm1w6Cg

Apa itu Decision Tree?

Decision Tree atau Pohon Keputusan adalah metode dalam data mining dan machine learning yang digunakan untuk mengklasifikasikan data serta membantu proses pengambilan keputusan berdasarkan aturan-aturan tertentu.

Metode ini menyajikan keputusan dalam bentuk struktur pohon — mulai dari akar (root), percabangan (branch), hingga daun (leaf) — sehingga mudah dipahami dan dianalisis bahkan tanpa latar belakang teknis yang dalam.

"Decision Tree lebih umum digunakan untuk menyelesaikan masalah klasifikasi ketimbang regresi — meskipun keduanya bisa ditangani."

Contoh nyata penggunaannya adalah dataset Titanic: dengan atribut jenis kelamin, usia, dan jumlah pasangan/saudara, pohon keputusan dapat memprediksi apakah seorang penumpang akan selamat atau tidak.

Istilah Penting dalam Decision Tree

Sebelum memahami cara kerjanya, kenali dulu 6 istilah fundamental berikut:

*Root Node* — Node pertama (akar) sebagai titik awal proses pengambilan keputusan dan pembagian data.  
*Decision Node* — Node internal yang berisi kondisi atau pertanyaan untuk membagi data ke beberapa cabang.  
*Leaf Node* — Node terakhir yang berisi hasil atau keputusan akhir dari proses klasifikasi.  
*Splitting* — Proses membagi sebuah node menjadi beberapa sub-node berdasarkan atribut tertentu.  
*Branch / Sub Tree* — Cabang yang terbentuk dari hasil splitting dan menghubungkan antar node.  
*Pruning* — Proses memangkas cabang tidak perlu untuk menyederhanakan model dan mencegah overfitting.

Cara Kerja Decision Tree

Algoritma Decision Tree bekerja secara rekursif melalui 4 tahapan utama:

1. *Pilih Atribut Terbaik sebagai Root Node*  
Pilih fitur yang paling baik memisahkan data menggunakan ukuran seperti Information Gain atau Gini Impurity. Atribut dengan nilai Information Gain tertinggi dipilih sebagai root.

2. *Bagi Data (Splitting)*  
Data dibagi menjadi subset berdasarkan nilai atribut yang dipilih. Setiap subset membentuk cabang baru dari pohon.

3. *Ulangi Secara Rekursif*  
Proses diulang pada setiap subset hingga semua data terklasifikasi atau kondisi berhenti terpenuhi (kedalaman maks, jumlah data minimum, dll.).

4. *Buat Leaf Node (Keputusan Akhir)*  
Jika subset sudah murni (semua kelas sama) atau tidak bisa dibagi lagi, node tersebut menjadi Leaf Node yang berisi prediksi akhir.

Dua kriteria utama pemilihan atribut terbaik adalah Information Gain (dipakai ID3/C4.5) dan Gini Impurity (dipakai CART). Keduanya mengukur seberapa "murni" hasil pembagian data.

Kelebihan & Kekurangan

*Kelebihan:*  
Mudah dipahami dan divisualisasikan  
Bisa menangani klasifikasi dan regresi  
Membantu memikirkan semua kemungkinan hasil  
Proses pengambilan keputusan dapat dijelaskan secara transparan  

*Kekurangan:*  
Bisa memiliki banyak lapisan, terlihat rumit  
Akurasi menurun pada data yang kompleks  
Pohon bisa terlalu besar dan sulit dikelola  
Kurang stabil dibanding beberapa algoritma lain  

Implementasi dengan Python

Berikut contoh implementasi Decision Tree menggunakan library scikit-learn:
# Step 1 — Install library yang dibutuhkan
# pip install scikit-learn pandas matplotlib

# Step 2 — Import dan siapkan data
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Step 3 — Split data training & testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4 — Buat dan latih model
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3
)
model.fit(X_train, y_train)

# Step 5 — Evaluasi akurasi
akurasi = accuracy_score(y_test, model.predict(X_test))
print(f"Akurasi: {akurasi:.2%}")
Parameter penting yang bisa disesuaikan: criterion (gini/entropy), max_depth untuk mengontrol kedalaman pohon, dan min_samples_split untuk pruning implisit.

Kesimpulan

Decision Tree adalah salah satu algoritma machine learning paling intuitif. Dengan struktur pohon yang terdiri dari Root Node, Decision Node, Leaf Node, Branch, Splitting, dan Pruning, metode ini bekerja membagi data berdasarkan atribut terbaik secara rekursif hingga menghasilkan keputusan akhir.

Keunggulan utamanya ada pada keterbacaan dan kemampuan visualisasi yang tinggi, namun tetap perlu diwaspadai risiko overfitting pada data yang kompleks. Karena kesederhanaan dan kemudahannya, Decision Tree banyak diterapkan di bidang pendidikan, kesehatan, bisnis, dan analisis data.
