import streamlit as st
import cv2
import numpy as np
import imutils
from imutils.perspective import four_point_transform
from PIL import Image

st.set_page_config(page_title="Scanner Lembar Jawaban", layout="centered")

def proses_lembar_jawaban(image_np, kunci_jawaban, jumlah_soal, jumlah_opsi=5):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    docCnt = None

    if len(cnts) > 0:
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                docCnt = approx
                break

    if docCnt is not None:
        paper = four_point_transform(image_np, docCnt.reshape(4, 2))
        warped = four_point_transform(gray, docCnt.reshape(4, 2))
    else:
        paper = image_np.copy()
        warped = gray.copy()

    thresh = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    questionCnts = []

    for c in cnts:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        if w >= 15 and h >= 15 and 0.8 <= ar <= 1.2:
            questionCnts.append(c)

    expected_bubbles = jumlah_soal * jumlah_opsi
    if len(questionCnts) != expected_bubbles:
        return None, None, f"Terdeteksi {len(questionCnts)} bulatan (seharusnya {expected_bubbles}). Pastikan foto terang, jelas, dan garis kotak tepi terlihat utuh."

    questionCnts = imutils.contours.sort_contours(questionCnts, method="top-to-bottom")[0]
    
    benar = 0
    hasil_detail = []
    opsi_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E'}
    rev_opsi_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}

    for (q, i) in enumerate(np.arange(0, len(questionCnts), jumlah_opsi)):
        cnts_baris = imutils.contours.sort_contours(questionCnts[i:i + jumlah_opsi])[0]
        bubbled = None

        for (j, c) in enumerate(cnts_baris):
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            mask = cv2.bitwise_and(thresh, thresh, mask=mask)
            total = cv2.countNonZero(mask)

            if bubbled is None or total > bubbled[0]:
                bubbled = (total, j)

        kunci_huruf = kunci_jawaban[q]
        kunci_idx = rev_opsi_map[kunci_huruf]
        jawaban_siswa_idx = bubbled[1]
        jawaban_siswa_huruf = opsi_map[jawaban_siswa_idx]

        color = (255, 0, 0)
        status = "Salah"
        if kunci_idx == jawaban_siswa_idx:
            color = (0, 255, 0)
            benar += 1
            status = "Benar"

        cv2.drawContours(paper, [cnts_baris[kunci_idx]], -1, color, 3)
        hasil_detail.append({
            "No": q + 1,
            "Siswa": jawaban_siswa_huruf,
            "Kunci": kunci_huruf,
            "Status": status
        })

    skor = (benar / float(jumlah_soal)) * 100.0
    return paper, (skor, benar, hasil_detail), None

st.title("📝 Scanner Lembar Jawaban")

# Langkah 1: Input Kunci Jawaban
with st.expander("1️⃣ Atur Jumlah Soal & Kunci Jawaban (Klik di sini)", expanded=True):
    jumlah_soal = st.number_input("Jumlah Soal", min_value=1, max_value=50, value=10, step=1)
    kunci_jawaban = {}
    cols = st.columns(2)
    for i in range(jumlah_soal):
        with cols[i % 2]:
            kunci_jawaban[i] = st.selectbox(f"No. {i+1}", ["A", "B", "C", "D", "E"], key=f"k_{i}")

# Langkah 2: Ambil Foto atau Upload
st.subheader("2️⃣ Foto / Upload Lembar Jawaban")
metode = st.radio("Pilih cara input gambar:", ["Upload dari Galeri / File", "Foto Langsung Pakai Kamera HP"])

if metode == "Foto Langsung Pakai Kamera HP":
    uploaded_file = st.camera_input("Arahkan kamera ke lembar jawaban")
else:
    uploaded_file = st.file_uploader("Pilih foto lembar jawaban", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    with st.spinner("Mengoreksi..."):
        hasil_gambar, data_skor, error_msg = proses_lembar_jawaban(image_np, kunci_jawaban, jumlah_soal)

    if error_msg:
        st.error(f"⚠️ {error_msg}")
    else:
        skor, benar, hasil_detail = data_skor
        st.success("✅ Koreksi Berhasil!")
        
        c1, c2 = st.columns(2)
        c1.metric("Nilai Akhir", f"{skor:.1f}")
        c2.metric("Benar", f"{benar} dari {jumlah_soal}")

        st.image(hasil_gambar, caption="Hijau = Benar | Merah = Kunci Seharusnya", use_container_width=True)
        st.dataframe(hasil_detail, use_container_width=True, hide_index=True)
