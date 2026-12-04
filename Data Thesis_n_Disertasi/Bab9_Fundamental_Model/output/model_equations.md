# Bab 9 — Audit Awal Model Medan

> Hasil ini hanya menyaring sektor materi skalar p4-q6. Ini belum merupakan Lagrangian induk lengkap dan belum menurunkan empat gaya fundamental.

## Parameter

- m = 1.0
- alpha = 1.0
- beta = 0.5
- omega referensi = 0.8860132205511224

## Persamaan yang diturunkan

- Potensial: U(s) = -alpha*s**2 + beta*s**3 + m**2*s
- Turunan: dU/ds = -2*alpha*s + 3*beta*s**2 + m**2
- Persamaan medan kompleks: Box(Psi) + (m^2 - 2*alpha*|Psi|^2 + 3*beta*|Psi|^4)*Psi = 0
- Limit vakum: omega_k^2 = |k|^2 + m^2
- Arus Noether: j^mu = i*(Psi_conj*d^mu(Psi) - Psi*d^mu(Psi_conj)); this is a model Noether charge, not yet identified with electric charge

## Gerbang analitik awal

- Potensial bounded below: True
- Vakum s=0 minimum global: True
- min U(s)/s: 0.5
- Jendela frekuensi Q-ball perlu: (0.7071067811865476, 1.0)
- omega referensi berada di jendela: True
- Status: **PASS SCREEN: passed initial analytic screening; no solution is proven.**

## Batas interpretasi

- Q Noether berasal dari simetri fase global model; belum sama dengan muatan listrik.
- Potensial p4-q6 menguji penguncian soliton; belum memuat dinamika respons indeks vakum.
- Kode ini tidak menguji gravitasi, elektromagnetisme, gaya kuat, gaya lemah, maupun kestabilan PDE penuh.
- Lolos jendela analitik adalah syarat perlu, bukan bukti bahwa solusi soliton stabil ada.

## File keluaran

- summary.json: parameter, persamaan, dan status gerbang.
- model_equations.md: ringkasan ini.
- potential_scan.csv: nilai U(s) dan U(s)/s untuk s yang dipindai.
