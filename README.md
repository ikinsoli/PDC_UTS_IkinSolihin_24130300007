# UTS IK508 Parallel and Distributed Computing

**Nama:** Ikin Solihin
**NIM:** 24130300007
**Mata kuliah:** IK508 Parallel and Distributed Computing, Universitas Cakrawala

Kode program untuk Soal 3 dan Soal 4 UTS. Jawaban lengkap (soal, penjelasan, hasil uji dan screenshot) ada di [`docs/UTS_IK508_Jawaban_IkinSolihin.pdf`](docs/UTS_IK508_Jawaban_IkinSolihin.pdf).

## Isi repository

| Folder | File | Isi |
| --- | --- | --- |
| `q3/` | `q3_original.cpp` | Program soal: race condition (stock = -3, sold = 8) lalu deadlock |
| `q3/` | `q3_fixed.cpp` | Perbaikan: `std::mutex` + `lock_guard`, `std::scoped_lock`, dan lock ordering |
| `q4a/` | `q4a_oddeven.cpp` | Odd-even transposition sort paralel dengan `std::thread` + `std::barrier` |
| `q4b/` | `q4b_knn.cpp` | KNN paralel: top-k lokal per thread, lalu reduksi di main thread |
| `q4c/` | `q4c_gaussian_blur.cu` | Gaussian blur 3×3 dengan CUDA, satu thread per piksel |
| `q4c/` | `q4c_colab.ipynb` | Notebook Google Colab: siapkan gambar, kompilasi, jalankan, tampilkan hasil |
| `screenshots/` | `*.png` | Bukti run di laptop dan di Colab |
| `docs/` | `*.pdf` | Dokumen jawaban UTS |

## Cara menjalankan

Soal 3, 4a dan 4b diuji di Windows 11 dengan g++ 14.2 (MinGW-w64). Soal 4c diuji di Google Colab dengan GPU Tesla T4.

```bash
# Soal 3
g++ -O2 -std=c++17 q3/q3_original.cpp -o q3_original   # macet di Part 2: hentikan dengan Ctrl+C
g++ -O2 -std=c++17 q3/q3_fixed.cpp    -o q3_fixed

# Soal 4a (butuh C++20 untuk std::barrier). Argumen = jumlah thread T
g++ -O2 -std=c++20 q4a/q4a_oddeven.cpp -o q4a
./q4a 4

# Soal 4b. Argumen = jumlah thread T
g++ -O2 -std=c++17 q4b/q4b_knn.cpp -o q4b
./q4b 4

# Soal 4c (GPU NVIDIA; stb_image.h dan stb_image_write.h di folder yang sama)
nvcc -O2 -arch=sm_75 -o blur q4c/q4c_gaussian_blur.cu
./blur input.jpg output_blur.png
```

Untuk Soal 4c, cara termudah adalah membuka `q4c/q4c_colab.ipynb` di Google Colab, memilih runtime GPU T4, lalu menjalankan semua sel. Notebook mengunduh header stb dan menyiapkan contoh gambar sendiri.

## Ringkasan hasil

Laptop uji: Intel Core i7-9750H, 6 core fisik / 12 thread logis.

**Soal 3**

| Program | Output |
| --- | --- |
| Original | `stock = -3, sold = 8`, lalu macet (deadlock) |
| Fixed | `stock = 0, sold = 5`, `customer = 950, venue = 50` |

**Soal 4a**: n = 100.000, input urutan terbalik

| T | Sekuensial | Paralel | Speedup |
| --- | --- | --- | --- |
| 1 | 3,41 s | 3,41 s | 1,00 |
| 2 | 3,36 s | 3,06 s | 1,10 |
| 4 | 3,36 s | 4,10 s | 0,82 |
| 6 | 3,51 s | 7,73 s | 0,45 |
| 12 | 3,54 s | 12,22 s | 0,29 |

Semua run menghasilkan array yang terurut. Speedup kecil karena algoritmanya fine-grained: ada 100.000 barrier, dan biayanya melebihi kerja per fase.

**Soal 4b**: n = 1.000.000, k = 5, semua run memberi class = 1

| T | Sekuensial (sort penuh) | Paralel | Speedup total |
| --- | --- | --- | --- |
| 1 | 84,3 ms | 6,17 ms | 13,7× |
| 2 | 85,0 ms | 4,54 ms | 18,7× |
| 12 | 89,3 ms | 4,25 ms | 21,0× |

Sebesar 13,7× berasal dari algoritma (`partial_sort` menggantikan `sort` penuh). Speedup dari thread saja 1,36–1,45×, karena loop jaraknya memory-bound.

**Soal 4c**: Tesla T4, CUDA 13.0

| Gambar | CPU | Kernel GPU | Speedup kernel | Piksel berbeda dari CPU |
| --- | --- | --- | --- | --- |
| 600 × 400 | 1,83 ms | 0,30 ms | 6,0× | 0 |
| 3840 × 2160 | 58,4 ms | 0,48 ms | 122× | 0 |

Waktu kernel belum termasuk `cudaMemcpy`.

![Hasil Gaussian blur](q4c/q4c_before_after.png)

## Lisensi pihak ketiga

`stb_image.h` dan `stb_image_write.h` (Sean Barrett) berlisensi public domain / MIT dan tidak disertakan di repository ini; notebook mengunduhnya dari [github.com/nothings/stb](https://github.com/nothings/stb). Contoh gambar *coffee* berasal dari scikit-image (public domain).
