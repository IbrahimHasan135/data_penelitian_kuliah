# Bab 11 — Audit Keputusan Model

Folder ini menyiapkan bukti untuk memutuskan apakah model kerja Bab 9–10 dipertahankan sebagai kandidat soliton klasik, direvisi, atau dieliminasi. Hasil skrip adalah bahan evaluasi, bukan keputusan otomatis dan bukan bukti bahwa kandidat merupakan materi fisik.

## Menjalankan semua uji

Dari root repository, aktifkan virtual environment yang sudah dipakai untuk Bab 10, lalu jalankan:

```bash
source venv/bin/activate
bash "Data Thesis_n_Disertasi/Bab11_Model_Decision/run_all_bab11.sh"
```

Runner memakai `venv/bin/python` bila tersedia. Semua keluaran berada dalam folder bertanggal:

```text
Data Thesis_n_Disertasi/Bab11_Model_Decision/output/full_run_YYYYMMDD_HHMMSS/
```

Ringkasan untuk ditinjau ada di `decision_report.md`, `decision_report.json`, dan `decision_matrix.csv`. Log lengkap ada di `run.log`.

## Uji yang dijalankan

1. **Batas bawah potensial dan vakum** — `01_global_potential_audit.py` menggunakan penyempurnaan kuadrat untuk memperoleh batas bawah cukup. Jika syarat analitik terpenuhi, skrip dapat menyatakan $V\geq0$ dan vakum sebagai minimum global untuk rentang asumsi yang ditulis. Jika tidak terpenuhi, hasilnya “belum tersertifikasi oleh batas ini”, bukan otomatis bukti bahwa potensial tidak stabil. Pemindaian numerik pada kotak yang makin luas hanya diagnostik.
2. **Sensitivitas parameter profil** — `02_parameter_robustness.py` menjalankan solver profil Bab 10 dengan mengubah satu parameter pada satu waktu. Bawaan runner memindai $g=0, 0.025, 0.05, 0.075, 0.1$, sementara parameter lain tetap. Untuk menguji parameter lain secara terpisah:

   ```bash
   python "Data Thesis_n_Disertasi/Bab11_Model_Decision/02_parameter_robustness.py" --parameter Mchi --values "0.6,0.8,1.0"
   python "Data Thesis_n_Disertasi/Bab11_Model_Decision/02_parameter_robustness.py" --parameter lambdachi --values "0,0.1,0.2"
   ```

   Profil BVP yang diterima tidak otomatis stabil. Pemindaian parameter terbatas juga tidak membuktikan seluruh ruang parameter.
3. **Evolusi multi-gangguan radial** — `03_perturbation_robustness.py` memakai solver evolusi Bab 10 untuk kontrol, gangguan skala positif pada beberapa amplitudo, gangguan skala negatif, benjolan fase, dan noise halus. Pemeriksaan tetap berjangka waktu terbatas dan radial; ini bukan bukti kestabilan nonlinear umum.
4. **Sensitivitas deformasi 3D** — `03_shape_deformation_sweep.py` menjalankan kontrol dan beberapa amplitudo deformasi nonsferis dengan solver bentuk Bab 10. Uji memakai satu kisi dan kotak periodik, sehingga perlu diulang pada kisi lebih halus dan kotak lebih besar sebelum menarik kesimpulan lebih kuat.
5. **Matriks keputusan** — `04_decision_report.py` menggabungkan hasil yang ada dan menuliskan batas interpretasi. Putusan akhir tetap perlu menilai apakah asumsi dan uji yang dilakukan cukup untuk mempertahankan, merevisi, atau mengeliminasi kandidat.

## Konvensi tanda kopling

Solver Bab 10 memakai suku kopling potensial $+g\chi|\Psi|^2$ (terlihat dari persamaan profil dan evolusi di `Bab10_Soliton_Matter`). Rumusan Bab 9 sebelumnya menulis tanda minus. Jika potensial diri $\chi$ genap dan tidak ada suku ganjil lain, perubahan variabel $\chi\mapsto-\chi$ memetakan kedua konvensi; tanda profil respons berubah, sedangkan observabel yang tidak bergantung pada tanda $\chi$ dapat tetap sama. Tetapkan satu konvensi secara konsisten di Lagrangian, persamaan, kode, dan uraian hasil.

## Batas kesimpulan

- Potensial gabungan yang terbukti memiliki batas bawah bukan berarti memiliki soliton stabil.
- $Q$ adalah muatan Noether simetri fase global; skrip tidak menyamakannya dengan muatan listrik.
- $\chi$ belum otomatis menjadi indeks bias atau sumber gravitasi.
- Keluaran akhir menyebut “kandidat soliton klasik” hanya untuk model, parameter, dan uji yang dijalankan. Elektromagnetisme, gravitasi, gaya nuklir kuat, dan gaya nuklir lemah belum diturunkan oleh paket ini.
- Bab 11 berfungsi memilih langkah berikut: pertahankan, revisi dan uji ulang, atau eliminasi model sebelum roadmap Bab 12–17 dilanjutkan.
