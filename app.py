import streamlit as st
import cv2
import numpy as np
import imutils
from imutils.perspective import four_point_transform
from PIL import Image

st.set_page_config(page_title="Scanner LJK Sekolah 40 Soal", layout="centered")

def proses_ljk_sekolah(image_np, kunci_jawaban, jumlah_soal=40):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    # Cari kontur kotak tabel jawaban utama (kotak persegi panjang besar di tengah kertas)
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    tableCnt = None

    if len(cnts) > 0:
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            (x, y, w, h) = cv2.boundingRect(approx)
            # Filter kotak tabel lebar (lebar lebih besar dari tinggi dan ukurannya cukup besar)
            if len(approx) == 4 and w > image_np.shape[1] * 0.5 and h > image_np.shape[0] * 0.15:
                tableCnt = approx
                break

    if tableCnt is None:
        return None, None, "Kotak tabel pilihan ganda tidak terdeteksi utuh. Pastikan seluruh garis kotak tabel 1–40 terlihat jelas, foto tegak lurus, dan cahaya terang."

    # Luruskan perspektif tepat pada kotak tabel jawaban
    warped_color = four_point_transform(image_np, tableCnt.reshape(4, 2))
    warped_gray = four_point_transform(gray, tableCnt.reshape(4, 2))

    # Resize ke ukuran standar agar proporsi grid 4 kolom x 10 baris selalu presisi
    W, H = 1000, 440
    warped_color = cv2.resize(warped_color, (W, H))
    warped_gray = cv2.resize(warped_gray, (W, H))

    # Deteksi goresan pulpen/pensil (tanda silang X) menggunakan Adaptive Threshold
    thresh = cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )

    # Konfigurasi proporsi tabel LJK 4 kolom (1-10, 11-20, 21-30, 31-40)
    header_h = int(H * 0.14)  # Tinggi baris header (Pilihan Ganda / A B C D E)
    row_h = (H - header_h) / 10.0
    block_w = W / 4.0

    opsi_huruf = ['A', 'B', 'C', 'D', 'E']
    rev_opsi = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}

    benar = 0
    hasil_detail = [None] * jumlah_soal

    # Loop 4 kolom besar (kolom 0 = no 1-10, kolom 1 = no 11-20, dst.)
    for col_block in range(4):
        x_block_start = col_block * block_w
        # Dalam 1 blok kolom, ada 6 sub-kolom: [No, A, B, C, D, E]
        sub_w = block_w / 6.0

        for row in range(10):
            nomor_soal = (col_block * 10) + row
            if nomor_soal >= jumlah_soal:
                continue

            y1 = int(header_h + row * row_h)
            y2 = int(header_h + (row + 1) * row_h)

            # Potong area dalam sel (beri margin 22% agar garis batas tabel tidak ikut terhitung)
            pad_y = int(row_h * 0.22)
            pad_x = int(sub_w * 0.22)

            max_pixel = -1
            pilihan_siswa_idx = 0

            for opt_idx in range(5):
                # +1 karena sub-kolom ke-0 adalah kolom nomor soal
                x1 = int(x_block_start + (opt_idx + 1) * sub_w)
                x2 = int(x_block_start + (opt_idx + 2) * sub_w)

                roi = thresh[y1 + pad_y : y2 - pad_y, x1 + pad_x : x2 - pad_x]
                filled = cv2.countNonZero(roi)

                if filled > max_pixel:
                    max_pixel = filled
                    pilihan_siswa_idx = opt_idx

            kunci_h = kunci_jawaban[nomor_soal]
            kunci_i = rev_opsi[kunci_h]
            siswa_h = opsi_huruf[pilihan_siswa_idx]

            # Gambar kotak penanda hasil koreksi pada gambar tabel
            kx1 = int(x_block_start + (kunci_i + 1) * sub_w) + 3
            kx2 = int(x_block_start + (kunci_i + 2) * sub_w) - 3

            if pilihan_siswa_idx == kunci_i:
                benar += 1
                status = "Benar"
                cv2.rectangle(warped_color, (kx1, y1 + 3), (kx2, y2 - 3), (0, 220, 0), 3)
            else:
                status = "Salah"
                # Kotak hijau di kunci jawaban yang benar
                cv2.rectangle(warped_color, (kx1, y1 + 3), (kx2, y2 - 3), (0, 220, 0), 2)
                # Kotak merah di jawaban siswa yang salah
                sx1 = int(x_block_start + (pilihan_siswa_idx + 1) * sub_w) + 3
                sx2 = int(x_block_start + (pilihan_siswa_idx + 2) * sub_w) - 3
                cv2.rectangle(warped_color, (sx1, y1 + 3), (sx2, y2 - 3), (255, 0, 0), 2)

            hasil_detail[nomor_soal] = {
                "No": nomor_soal + 1,
                "Siswa": siswa_h,
                "Kunci": kunci_h,
                "Status": status
            }

    skor = (benar / float(jumlah_soal)) * 100.0
    return warped_color, (skor, benar, hasil_detail), None

# --- ANTARMUKA PENGGUNA ---
st.title("📝 Scanner LJK Sekolah (40 Soal)")
st.caption("Khusus lembar jawaban format tabel 4 kolom (No. 1–40) dengan tanda silang (X).")

with st.expander("1️⃣ Masukkan Kunci Jawaban (No. 1 - 40)", expanded=True):
    jumlah_soal = st.number_input("Jumlah Soal Aktif", min_value=1, max_value=40, value=40, step=1)
    kunci_jawaban = {}
    for i in range(jumlah_soal):
        kunci_jawaban[i] = st.selectbox(f"No. {i+1}", ["A", "B", "C", "D", "E"], key=f"k_{i}")

st.subheader("2️⃣ Foto / Upload Lembar Jawaban")
st.info("💡 Tips Foto Akurat: Arahkan kamera tegak lurus (tidak miring), pastikan seluruh **kotak tabel 1–40** masuk frame dengan jelas dan terang.")

metode = st.radio("Pilih cara input gambar:", ["Upload dari Galeri / File", "Foto Langsung Pakai Kamera HP"])

if metode == "Foto Langsung Pakai Kamera HP":
    uploaded_file = st.camera_input("Foto lembar jawaban")
else:
    uploaded_file = st.file_uploader("Pilih foto lembar jawaban", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    with st.spinner("Mendeteksi tabel & mengoreksi tanda silang..."):
        hasil_gambar, data_skor, error_msg = proses_ljk_sekolah(image_np, kunci_jawaban, jumlah_soal)

    if error_msg:
        st.error(f"⚠️ {error_msg}")
    else:
        skor, benar, hasil_detail = data_skor
        st.success("✅ Koreksi Selesai!")

        c1, c2 = st.columns(2)
        c1.metric("Nilai PG", f"{skor:.1f}")
        c2.metric("Benar", f"{benar} dari {jumlah_soal}")

        st.image(hasil_gambar, caption="Kotak Hijau = Kunci Benar | Kotak Merah = Jawaban Siswa Salah", use_container_width=True)
        st.dataframe(hasil_detail, use_container_width=True, hide_index=True)
        
