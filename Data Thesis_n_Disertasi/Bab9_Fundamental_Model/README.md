# Bab 9 — Audit Awal Model Medan

Folder ini memulai pemeriksaan matematis kandidat model materi p4-q6 dari Bab 5–8. Skrip menurunkan persamaan medan kompleks dari Lagrangian skalar kanonik dan memeriksa batas dasar potensial, vakum, serta jendela frekuensi Q-ball.

**Ini belum Lagrangian induk lengkap Bab 9 dan belum menurunkan empat gaya.** Kode ini sengaja membatasi klaim pada sektor materi skalar saat ini. Respons indeks vakum, dinamika fase elektromagnetik, dan sektor gaya lain belum dimasukkan.

## Jalankan

Dari root repository:

~~~bash
python3 -m pip install -r "Data Thesis_n_Disertasi/Bab9_Fundamental_Model/requirements.txt"
python3 "Data Thesis_n_Disertasi/Bab9_Fundamental_Model/run_bab9_model_audit.py"
~~~

Atau masuk ke folder ini dan jalankan:

~~~bash
cd "Data Thesis_n_Disertasi/Bab9_Fundamental_Model"
python3 -m pip install -r requirements.txt
python3 run_bab9_model_audit.py
~~~

Nilai bawaan memakai parameter kerja Bab 8: m=1, alpha=1, beta=0.5, dan frekuensi referensi omega=0.8860132205511224. Nilai dapat diubah:

~~~bash
python3 run_bab9_model_audit.py --m 1 --alpha 1 --beta 0.5 --omega 0.8860132205511224
~~~

## Lokasi hasil

Hasil otomatis disimpan di:

Data Thesis_n_Disertasi/Bab9_Fundamental_Model/output/

- summary.json — parameter dan status pemeriksaan.
- model_equations.md — persamaan dan interpretasi ringkas.
- potential_scan.csv — tabel pemindaian U(s) dan U(s)/s.

Opsi --output-dir PATH dapat dipakai untuk menentukan lokasi lain. Jika skrip dijalankan dari mana pun tanpa opsi itu, hasil tetap masuk ke folder output di dalam folder Bab 9.

## Yang dihitung

- Turunan potensial p4-q6 dan persamaan gerak dua komponen real yang setara dengan medan kompleks.
- Massa kuadrat dan dispersi pada limit amplitudo kecil.
- Apakah potensial terbatas dari bawah dan apakah s=0 merupakan vakum global.
- Syarat analitik perlu untuk jendela frekuensi Q-ball serta posisi frekuensi referensi di dalam jendela itu.

Lolos pemeriksaan analitik hanya berarti kandidat layak diteruskan ke penyelesaian profil. Itu belum membuktikan adanya profil stabil. Berikutnya, Lagrangian induk perlu diperluas atau diturunkan agar respons medium dan fase ikut berasal dari model yang sama, lalu kandidatnya diuji kembali.
