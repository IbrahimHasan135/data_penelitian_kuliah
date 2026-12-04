# Bab 10 — Soliton sebagai Model Materi

Paket ini menguji kandidat model Bab 9: medan kompleks `Psi` dengan potensial p4–q6, ditambah medan respons real `chi` dan kopling `g chi |Psi|^2`. Semua parameter tetap dalam satuan model ternormalisasi. Paket ini tidak menganggap `chi` sebagai indeks bias, muatan fase sebagai muatan listrik, atau kestabilan satu simulasi sebagai bukti umum.

## Persiapan

Jalankan dari repository yang sudah memiliki `venv`:

```bash
source venv/bin/activate
python -m pip install -r "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/requirements.txt"
```

Untuk menjalankan rangkaian simulasi dan membuat paket gambar Bab 10 sekaligus:

```bash
bash "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/run_all_bab10.sh"
```

Runner otomatis memakai `venv/bin/python` di root repository jika tersedia. Proses uji pasangan 3D, uji bentuk 3D, dan beberapa pemindaian profil dapat memerlukan waktu lebih lama. Kemajuan tampil di terminal dan disimpan ke `run.log`; status akhir ada di `run_status.txt`. Paket gambar dan keterangannya dibuat di subfolder `figures/`.

Kalau hasil simulasi 1–7 sudah ada dan hanya ingin membuat gambar tanpa mengulang simulasi:

```bash
python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/09_plot_bab10_results.py" \
  "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/full_run_YYYYMMDD_HHMMSS"
```

Semua hasil masuk ke `Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/`.

## Urutan simulasi

1. **Profil statik dan cabang frekuensi**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/01_solve_profiles.py"
   ```

   Menghasilkan solusi BVP radial jika solver konvergen, `profile_branch.npz`, tabel CSV, dan satu plot profil. Parameter bawaan memakai `g=0.05`, `Mchi=0.8`, `lambda_chi=0.1`. Jika solver gagal, jangan lanjut menganggap kegagalan itu bukti model mustahil: coba rentang frekuensi/grid yang berbeda dan periksa sensitivitas parameter.

   Untuk perbandingan Bab 10 yang adil, jalankan juga baseline tanpa respons dan simpan terpisah:

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/01_solve_profiles.py" --g 0 --output-dir "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/baseline_g0"
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/01_solve_profiles.py" --g 0.05 --output-dir "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/coupled_g005"
   ```

   Masukkan `--profile ".../output/coupled_g005/profile_branch.npz"` ke skrip 02–06 untuk menganalisis cabang gabungan; ulangi dengan `baseline_g0/profile_branch.npz` untuk kontrol p4–q6. Jangan membandingkan hasil dengan parameter lain berubah sekaligus.

2. **Audit energi, muatan, ambang peluruhan, dan minimum potensial terbatas**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/02_energy_charge_audit.py"
   ```

   Scan potensial menggunakan rentang numerik terbatas, jadi tidak membuktikan minimum global. `E < m|Q|` hanya pemeriksaan ambang peluruhan menjadi kuanta bebas.

3. **Spektrum kestabilan linear radial**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/03_linear_stability.py" --omega 0.89
   ```

   Memeriksa gangguan sferis `ell=0`. Mode nonsferis belum dicakup. Mode dengan bagian real positif adalah kandidat ketidakstabilan; mode netral/artefak batas harus diperiksa lewat resolusi lain.

4. **Evolusi waktu radial dengan respons medium dinamis**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/04_dynamic_stability.py" --omega 0.89 --perturb scale_plus --amplitude 0.01
   ```

   Pilih `--perturb none`, `scale_plus`, `scale_minus`, `phase_bump`, atau `noise`. Periksa drift energi/muatan, refleksi batas, lalu ulangi dengan domain lebih besar dan `dt/dr` lebih halus.

5. **Fase relatif dan polaritas muatan Noether**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/05_phase_polarity.py" --omega 0.89
   ```

   Mode bawaan memeriksa transformasi fase global dan konjugasi kompleks, lalu membandingkan energi awal pasangan dua soliton pada beda fase `0`, `pi/2`, `pi`, dan `3pi/2`, serta kasus muatan berlawanan. Untuk evolusi 3D eksploratif:

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/05_phase_polarity.py" --omega 0.89 --execute --grid 48 --dx 0.6 --separation 12 --tmax 3
   ```

   Ini memakai superposisi profil sebagai data awal dan batas periodik. Perbedaan energi awal menunjukkan ketergantungan konfigurasi fase, tetapi belum merupakan hukum gaya atau bukti polaritas listrik. Ulangi dengan kotak lebih besar dan resolusi berbeda.

6. **Hamburan gelombang uji pada profil `chi(r)`**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/06_medium_response.py" --omega 0.89 --probe-min 1.05 --probe-max 2.0
   ```

   Menghitung pergeseran fase gelombang s dan rasio bilangan gelombang lokal sebagai *proxy* indeks. Ini belum mengidentifikasi `chi` sebagai indeks optik; interpretasi itu perlu diturunkan dari dispersi yang terukur.

7. **Konvergensi grid dan batas domain**

   Jalankan solver profil dengan resolusi/domain berbeda dan simpan ke folder terpisah:

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/01_solve_profiles.py" --points 350 --rmax 24 --output-dir "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/coarse"
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/01_solve_profiles.py" --points 700 --rmax 36 --output-dir "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/fine"
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/07_convergence_audit.py" "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/coarse/profile_branch.npz" "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/output/fine/profile_branch.npz" --omega 0.89
   ```

   Bandingkan $E$, $Q$, dan norma profil pada frekuensi yang sama. Uji batas waktu/domain dan langkah waktu terpisah untuk simulasi dinamik.

8. **Respons terhadap deformasi bentuk 3D**

   ```bash
   python "Data Thesis_n_Disertasi/Bab10_Soliton_Matter/08_3d_shape_stability.py" --omega 0.89 --deformation 0.05 --grid 40 --dx 0.6 --tmax 5
   ```

   Menguji satu profil yang sedikit diregangkan pada satu sumbu, dengan medan respons `chi` ikut dideformasi. Ini menambah uji nonradial yang tidak dicakup oleh simulasi radial 04. Ulangi dengan `--deformation 0` sebagai kontrol, lalu ubah ukuran kotak dan resolusi secara terpisah. Batas periodik dan satu durasi uji tetap membatasi kesimpulan.

## Keluaran utama

- `output/profile_branch.npz`, `profile_branch.csv`, `example_profile.png`
- `output/energy_charge_audit.csv`, `energy_charge_summary.json`
- `output/linear_stability_eigenvalues.csv`, `linear_stability_summary.json`
- `output/dynamics/dynamic_diagnostics.csv`, `dynamic_summary.json`, `dynamic_diagnostics.png`
- `output/phase_polarity/phase_polarity_summary.json` dan CSV evolusi pasangan jika `--execute`
- `output/medium_response/medium_probe.csv`, `medium_response_summary.json`
- `output/convergence/resolution_comparison.csv`, `resolution_summary.json`
- `output/shape_stability/shape_stability.csv`, `shape_stability_summary.json`
- `output/full_run_.../figures/` berisi grafik cabang profil, energi/muatan, spektrum radial, dinamika, pasangan fase, hamburan medium, konvergensi, dan respons bentuk 3D jika datanya tersedia.

## Interpretasi yang diperbolehkan

- `g=0` adalah pembanding p4–q6; hasil untuk `g != 0` hanya berlaku pada parameter yang benar-benar diuji.
- Solusi BVP yang konvergen membuktikan profil numerik untuk kisi dan toleransi tertentu, bukan kestabilan.
- Klaim kestabilan memerlukan spektrum gangguan, evolusi waktu, dan pemeriksaan konvergensi.
- Simetri fase global memberi muatan Noether bertanda. Itu belum muatan listrik; medan gauge dan pengujian yang sesuai belum ada.
- Respons medium disebut indeks efektif hanya jika definisi indeks diturunkan dari hubungan dispersi/kecepatan gelombang yang diukur.
- Bab 10 menguji solusi soliton klasik pada model kandidat; hasil numerik belum cukup untuk menyebutnya materi fisik atau menurunkan empat gaya fundamental.
- Penutup Bab 10 mencatat perlunya Bab 11 khusus untuk menilai apakah model dan sifat soliton yang diperoleh sudah memadai sebagai model materi. Roadmap lama Bab 11–16 bergeser menjadi Bab 12–17.
