import io
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import glob
import zipfile
from PIL import Image
from ultralytics import YOLO

# ==========================================
# KONFIGURASI HALAMAN & FOLDER HISTORY
# ==========================================
st.set_page_config(
    page_title="Program Deteksi Lingkungan Sekolah Dasar",
    page_icon="🏫",
    layout="wide"
)

# ==========================================
# CUSTOM CSS: NUANSA BIRU (OCEAN / NAVY BLUE)
# ==========================================
st.markdown(
    """
    <style>
    /* Latar Belakang Utama */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #061224 0%, #0A1D3B 55%, #0D254C 100%);
        color: #F0F9FF;
    }

    [data-testid="stHeader"] {
        background: rgba(6, 18, 36, 0.85);
        backdrop-filter: blur(8px);
    }

    /* Sidebar Nuansa Biru Gelap */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #081830 0%, #0E2954 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
    }

    [data-testid="stSidebar"] * {
        color: #E0F2FE;
    }

    /* Hero Header Banner */
    .blue-hero {
        background: linear-gradient(135deg, #0C2D5E 0%, #1D4ED8 55%, #0284C7 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        border: 1px solid rgba(125, 211, 252, 0.35);
        box-shadow: 0 8px 24px rgba(2, 132, 199, 0.25);
        margin-bottom: 1.2rem;
    }
    .blue-hero h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    .blue-hero p {
        color: #BAE6FD;
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Teks Heading & Label */
    h1, h2, h3, h4, p, label, .stMarkdown {
        color: #F0F9FF !important;
    }

    /* Kartu Metrik */
    [data-testid="stMetric"] {
        background: rgba(14, 41, 84, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-left: 4px solid #38BDF8;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }
    [data-testid="stMetricLabel"] {
        color: #93C5FD !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }

    /* Tombol Primary (Gradasi Biru) */
    button[kind="primary"] {
        background: linear-gradient(90deg, #2563EB 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out;
    }
    button[kind="primary"]:hover {
        background: linear-gradient(90deg, #1D4ED8 0%, #0369A1 100%) !important;
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.55);
        transform: translateY(-1px);
    }

    /* Tombol Secondary & Download */
    button[kind="secondary"], [data-testid="stDownloadButton"] button {
        background-color: #102C57 !important;
        color: #E0F2FE !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    button[kind="secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }

    /* Tabs Navigasi */
    [data-testid="stTabs"] [role="tablist"] {
        background-color: rgba(10, 29, 59, 0.8);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid rgba(56, 189, 248, 0.25);
        gap: 6px;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #93C5FD !important;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.45rem 1rem;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, #1D4ED8, #0284C7) !important;
        color: #FFFFFF !important;
        border-bottom: none !important;
    }

    /* Expander & Container Berbingkai */
    [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(12, 36, 74, 0.55) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 10px !important;
    }

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(14, 41, 84, 0.5) !important;
        border: 1.5px dashed #38BDF8 !important;
        border-radius: 10px !important;
    }

    /* Input Fields & Selectbox agar tetap kontras */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    .stTextInput input,
    .stNumberInput input {
        background-color: #0B2244 !important;
        color: #F0F9FF !important;
        border-color: rgba(56, 189, 248, 0.4) !important;
    }

    /* Progress Bar */
    [data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #38BDF8, #2563EB) !important;
    }

    /* Alert / Info Box */
    [data-testid="stAlert"] {
        background-color: rgba(14, 52, 102, 0.75) !important;
        border: 1px solid #38BDF8 !important;
        color: #E0F2FE !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

HISTORY_DIR = "history_data"
HISTORY_FILE = os.path.join(HISTORY_DIR, "history.json")
os.makedirs(HISTORY_DIR, exist_ok=True)

# Daftar kelas utama konteks Sekolah Dasar
SD_TARGET_CLASSES = [
    "Siswa Seragam Merah Putih",
    "Siswa Seragam Pramuka",
    "Tas Sekolah",
    "Sepeda",
    "Buku",
    "Lapangan",
    "Guru",
    "Kursi Kelas",
    "Meja Kelas",
    "Botol Minum",
]

# Mapping class COCO ke kelas SD (untuk mode demo jika belum pakai custom best.pt)
COCO_TO_SD = {
    1: "Sepeda",
    24: "Tas Sekolah",
    26: "Tas Sekolah",
    28: "Tas Sekolah",
    39: "Botol Minum",
    56: "Kursi Kelas",
    60: "Meja Kelas",
    73: "Buku",
}

# Palet Warna Region bernuansa Biru & Sian (format BGR OpenCV)
REGION_COLORS = [
    (255, 191, 0),   # Region 1: Deep Sky Blue
    (255, 255, 0),   # Region 2: Electric Cyan
    (235, 130, 50),  # Region 3: Royal Blue
]

# ==========================================
# FUNGSI HISTORY (SIMPAN, MUAT, HAPUS)
# ==========================================
def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history_entry(entry):
    history = load_history()
    history.insert(0, entry)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def delete_history_entry(entry_id):
    history = load_history()
    new_history = []
    for item in history:
        if item["id"] == entry_id:
            for key in ["media_path", "excel_path"]:
                if item.get(key) and os.path.exists(item[key]):
                    os.remove(item[key])
        else:
            new_history.append(item)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(new_history, f, indent=2, ensure_ascii=False)


def clear_all_history():
    if os.path.exists(HISTORY_DIR):
        shutil.rmtree(HISTORY_DIR)
    os.makedirs(HISTORY_DIR, exist_ok=True)


# ==========================================
# FUNGSI IMAGE DATA ENHANCEMENT
# ==========================================
def apply_enhancement(image_bgr, method, brightness=0, contrast=1.0, clahe_clip=2.5):
    img = image_bgr.copy()

    if brightness != 0 or contrast != 1.0:
        img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    if method == "HE (Histogram Equalization)":
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    elif method == "CLAHE":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    elif method == "CS (Contrast Stretching)":
        out = np.zeros_like(img)
        for i in range(3):
            channel = img[:, :, i]
            p2, p98 = np.percentile(channel, (2, 98))
            if p98 > p2:
                stretched = (channel - p2) * (255.0 / (p98 - p2))
                out[:, :, i] = np.clip(stretched, 0, 255).astype(np.uint8)
            else:
                out[:, :, i] = channel
        img = out

    return img


# ==========================================
# KLASIFIKASI SERAGAM (FALLBACK MODE COCO)
# ==========================================
def classify_person_uniform(frame_bgr, box_xyxy):
    """Heuristik warna HSV untuk membedakan Merah Putih, Pramuka, dan Guru saat memakai model COCO."""
    x1, y1, x2, y2 = box_xyxy
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return "Guru"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total_px = crop.shape[0] * crop.shape[1]

    # Mask warna merah (seragam bawah SD)
    red1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 70, 50]), np.array([180, 255, 255]))
    red_ratio = np.count_nonzero(cv2.bitwise_or(red1, red2)) / total_px

    # Mask warna putih (seragam atas SD)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
    white_ratio = np.count_nonzero(white_mask) / total_px

    # Mask warna cokelat/khaki (seragam Pramuka)
    brown_mask = cv2.inRange(hsv, np.array([10, 45, 40]), np.array([28, 220, 210]))
    brown_ratio = np.count_nonzero(brown_mask) / total_px

    if red_ratio > 0.08 and white_ratio > 0.12:
        return "Siswa Seragam Merah Putih"
    elif brown_ratio > 0.18:
        return "Siswa Seragam Pramuka"
    else:
        return "Guru"


# ==========================================
# FUNGSI MULTI-REGION & DETEKSI
# ==========================================
def build_regions(width, height, region_configs):
    regions = []
    for idx, cfg in enumerate(region_configs):
        x1 = int(width * cfg["x"][0] / 100)
        x2 = int(width * cfg["x"][1] / 100)
        y1 = int(height * cfg["y"][0] / 100)
        y2 = int(height * cfg["y"][1] / 100)
        poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        regions.append({
            "name": cfg["name"],
            "polygon": poly,
            "color": REGION_COLORS[idx % len(REGION_COLORS)],
        })
    return regions


def process_frame_detections(frame_bgr, results, model, is_coco, selected_labels, regions, track_mode=False):
    """Menganalisis hasil YOLO pada 1 frame, menggambar bbox + multi-region, dan mengembalikan statistik."""
    annotated = frame_bgr.copy()
    detections = []
    region_counts = {r["name"]: 0 for r in regions}
    region_ids = {r["name"]: set() for r in regions}

    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            track_id = int(box.id[0]) if (track_mode and box.id is not None) else None

            # Tentukan label kelas
            if is_coco:
                if cls_id == 0:
                    label = classify_person_uniform(frame_bgr, (x1, y1, x2, y2))
                elif cls_id in COCO_TO_SD:
                    label = COCO_TO_SD[cls_id]
                else:
                    continue
            else:
                label = model.names[cls_id]

            if selected_labels and label not in selected_labels:
                continue

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            in_regions = []
            box_color = (255, 160, 60)  # Biru lembut untuk objek di luar zona

            for r in regions:
                if cv2.pointPolygonTest(r["polygon"], (cx, cy), False) >= 0:
                    in_regions.append(r["name"])
                    region_counts[r["name"]] += 1
                    box_color = r["color"]
                    if track_id is not None:
                        region_ids[r["name"]].add(track_id)

            id_str = f"ID:{track_id} " if track_id is not None else ""
            text = f"{id_str}{label} {conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(annotated, (cx, cy), 4, box_color, -1)
            cv2.putText(annotated, text, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2, cv2.LINE_AA)

            detections.append({
                "Track ID": track_id if track_id is not None else "-",
                "Kelas": label,
                "Confidence": round(conf, 4),
                "Zona": ", ".join(in_regions) if in_regions else "Di Luar Zona",
            })

    # Gambar overlay semua region
    for r in regions:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [r["polygon"]], color=r["color"])
        cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)
        cv2.polylines(annotated, [r["polygon"]], isClosed=True, color=r["color"], thickness=2)

        tx, ty = r["polygon"][0][0], max(25, r["polygon"][0][1] - 8)
        r_label = f"{r['name']}: {region_counts[r['name']]}"
        cv2.putText(annotated, r_label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, r["color"], 2, cv2.LINE_AA)

    return annotated, detections, region_counts, region_ids


# ==========================================
# FUNGSI EXPORT LAPORAN EXCEL (BEFORE vs AFTER)
# ==========================================
def generate_excel_report(before_dets, after_dets, before_reg, after_reg, meta_info):
    """Membuat file Excel (.xlsx) perbandingan Sebelum dan Setelah Image Enhancement."""
    output = io.BytesIO()

    avg_conf_before = np.mean([d["Confidence"] for d in before_dets]) if before_dets else 0.0
    avg_conf_after = np.mean([d["Confidence"] for d in after_dets]) if after_dets else 0.0

    # Sheet 1: Ringkasan Perbandingan
    summary_rows = [
        {"Metrik": "Tanggal & Waktu", "Sebelum Enhancement": meta_info["timestamp"], "Setelah Enhancement": meta_info["timestamp"], "Selisih": "-"},
        {"Metrik": "Nama File", "Sebelum Enhancement": meta_info["filename"], "Setelah Enhancement": meta_info["filename"], "Selisih": "-"},
        {"Metrik": "Model YOLO11", "Sebelum Enhancement": meta_info["model"], "Setelah Enhancement": meta_info["model"], "Selisih": "-"},
        {"Metrik": "Metode Enhancement", "Sebelum Enhancement": "Original (None)", "Setelah Enhancement": meta_info["enhancement"], "Selisih": "-"},
        {"Metrik": "Total Objek Terdeteksi", "Sebelum Enhancement": len(before_dets), "Setelah Enhancement": len(after_dets), "Selisih": len(after_dets) - len(before_dets)},
        {"Metrik": "Rata-rata Confidence", "Sebelum Enhancement": round(float(avg_conf_before), 4), "Setelah Enhancement": round(float(avg_conf_after), 4), "Selisih": round(float(avg_conf_after - avg_conf_before), 4)},
    ]

    for r_name in before_reg.keys():
        b_val = before_reg.get(r_name, 0)
        a_val = after_reg.get(r_name, 0)
        summary_rows.append({
            "Metrik": f"Jumlah di {r_name}",
            "Sebelum Enhancement": b_val,
            "Setelah Enhancement": a_val,
            "Selisih": a_val - b_val,
        })

    df_summary = pd.DataFrame(summary_rows)

    # Sheet 2: Perbandingan Per Kelas
    all_classes = sorted(list(set([d["Kelas"] for d in before_dets] + [d["Kelas"] for d in after_dets])))
    class_rows = []
    for cls in all_classes:
        b_cnt = sum(1 for d in before_dets if d["Kelas"] == cls)
        a_cnt = sum(1 for d in after_dets if d["Kelas"] == cls)
        class_rows.append({
            "Kelas Objek": cls,
            "Sebelum Enhancement": b_cnt,
            "Setelah Enhancement": a_cnt,
            "Selisih": a_cnt - b_cnt,
        })
    df_class = pd.DataFrame(class_rows) if class_rows else pd.DataFrame(columns=["Kelas Objek", "Sebelum Enhancement", "Setelah Enhancement", "Selisih"])

    # Sheet 3 & 4: Detail Deteksi
    df_before_detail = pd.DataFrame(before_dets) if before_dets else pd.DataFrame(columns=["Track ID", "Kelas", "Confidence", "Zona"])
    df_after_detail = pd.DataFrame(after_dets) if after_dets else pd.DataFrame(columns=["Track ID", "Kelas", "Confidence", "Zona"])

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Ringkasan Perbandingan", index=False)
        df_class.to_excel(writer, sheet_name="Perbandingan Per Kelas", index=False)
        df_before_detail.to_excel(writer, sheet_name="Detail Sebelum Enhancement", index=False)
        df_after_detail.to_excel(writer, sheet_name="Detail Setelah Enhancement", index=False)

    return output.getvalue()


@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)


# ==========================================
# HEADER BANNER & SIDEBAR PENGATURAN
# ==========================================
st.markdown(
    """
    <div class="blue-hero">
        <h1>🏫 Project Deteksi Lingkungan Sekolah Dasar</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Model YOLO11")
    model_choice = st.selectbox(
        "Pilih Model",
        ["Custom (.pt)", "yolo11n.pt (Nano - Cepat)", "yolo11s.pt (Small)", "yolo11m.pt (Medium)"]
    )
    if model_choice == "Custom (.pt)":
        model_path = st.text_input("Path Model Custom", value="best.pt")
    else:
        model_path = model_choice.split(" ")[0]

    conf_thresh = st.slider("Confidence Threshold", 0.10, 1.00, 0.40, 0.05)

try:
    model = load_model(model_path)
except Exception as e:
    st.error(f"Gagal memuat model '{model_path}': {e}")
    st.stop()

is_coco = (len(model.names) == 80 and model.names.get(0) == "person")
available_labels = SD_TARGET_CLASSES if is_coco else list(model.names.values())

with st.sidebar:
    selected_labels = st.multiselect(
        "Filter Kelas Objek SD",
        options=available_labels,
        default=available_labels
    )

    st.divider()
    st.header("✨ Image Data Enhancement")
    enhance_method = st.selectbox(
        "Metode Enhancement",
        ["CLAHE", "HE (Histogram Equalization)", "CS (Contrast Stretching)", "None (Original)"]
    )
    clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 10.0, 2.5, 0.5) if enhance_method == "CLAHE" else 2.5
    brightness = st.slider("Brightness", -100, 100, 0, 5)
    contrast = st.slider("Contrast", 0.5, 2.5, 1.0, 0.1)

    st.divider()
    st.header("📍 Region")
    enable_tracking = st.checkbox("Aktifkan Object Tracking (Video)", value=True)

    if "regions_list" not in st.session_state:
        st.session_state["regions_list"] = [
            {"id": 1, "name": "Region 1", "x": (5, 45), "y": (20, 85)},
            {"id": 2, "name": "Region 2", "x": (55, 95), "y": (20, 85)},
        ]
        st.session_state["next_region_id"] = 3

    if st.button("➕ Tambah Region", use_container_width=True):
        rid = st.session_state["next_region_id"]
        st.session_state["next_region_id"] += 1
        st.session_state["regions_list"].append({
            "id": rid,
            "name": f"Region {rid}",
            "x": (25, 75),
            "y": (25, 75),
        })

    region_configs = []
    delete_idx = None
    for i, reg in enumerate(st.session_state["regions_list"]):
        rid = reg["id"]
        with st.expander(f"Pengaturan {reg['name']}", expanded=(i == 0)):
            z_name = st.text_input("Nama Region", value=reg["name"], key=f"rname_{rid}")
            z_x = st.slider("Horizontal (%)", 0, 100, reg["x"], key=f"rx_{rid}")
            z_y = st.slider("Vertikal (%)", 0, 100, reg["y"], key=f"ry_{rid}")
            reg["name"] = z_name
            reg["x"] = z_x
            reg["y"] = z_y
            if st.button("🗑️ Hapus Region", key=f"del_reg_{rid}", use_container_width=True):
                delete_idx = i
            else:
                region_configs.append({"name": z_name, "x": z_x, "y": z_y})

    if delete_idx is not None:
        st.session_state["regions_list"].pop(delete_idx)
        st.rerun()


# ==========================================
# TABS UTAMA
# ==========================================
tab_img, tab_vid, tab_hist, tab_train = st.tabs([
    "🖼️ Deteksi Gambar",
    "🎥 Deteksi Video",
    "🗂️ Riwayat Deteksi",
    "🏋️ Training Model"
])

# ------------------------------------------
# TAB 1: DETEKSI GAMBAR
# ------------------------------------------
with tab_img:
    uploaded_img = st.file_uploader("Unggah gambar lingkungan Sekolah Dasar (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img).convert("RGB")
        orig_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        enhanced_bgr = apply_enhancement(orig_bgr, enhance_method, brightness, contrast, clahe_clip)

        h, w = orig_bgr.shape[:2]
        regions = build_regions(w, h, region_configs)

        coco_filter = [0] + list(COCO_TO_SD.keys()) if is_coco else None

        # 1. Deteksi SEBELUM Enhancement
        res_before = model.predict(orig_bgr, conf=conf_thresh, classes=coco_filter, verbose=False)
        ann_before, dets_before, reg_before, _ = process_frame_detections(
            orig_bgr, res_before, model, is_coco, selected_labels, regions
        )

        # 2. Deteksi SETELAH Enhancement
        res_after = model.predict(enhanced_bgr, conf=conf_thresh, classes=coco_filter, verbose=False)
        ann_after, dets_after, reg_after, _ = process_frame_detections(
            enhanced_bgr, res_after, model, is_coco, selected_labels, regions
        )

        # Metrik Perbandingan
        m1, m2, m3 = st.columns(3)
        m1.metric("Objek (Sebelum Enhancement)", len(dets_before))
        m2.metric("Objek (Setelah Enhancement)", len(dets_after), delta=len(dets_after) - len(dets_before))
        m3.metric("Total Region Aktif", len(regions))

        # Visualisasi Side-by-Side
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Sebelum Enhancement")
            st.image(cv2.cvtColor(ann_before, cv2.COLOR_BGR2RGB), use_container_width=True)
        with c2:
            st.subheader(f"Setelah Enhancement ({enhance_method})")
            st.image(cv2.cvtColor(ann_after, cv2.COLOR_BGR2RGB), use_container_width=True)

        # Generate Laporan Excel
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta = {
            "timestamp": now_str,
            "filename": uploaded_img.name,
            "model": model_path,
            "enhancement": f"{enhance_method} (B:{brightness}, C:{contrast})",
        }
        excel_bytes = generate_excel_report(dets_before, dets_after, reg_before, reg_after, meta)

        col_dl, col_sv = st.columns(2)
        with col_dl:
            st.download_button(
                label="📥 Download Laporan Excel (Before vs After)",
                data=excel_bytes,
                file_name=f"laporan_sd_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
        with col_sv:
            if st.button("💾 Simpan ke Riwayat (History)"):
                entry_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                img_path = os.path.join(HISTORY_DIR, f"{entry_id}.jpg")
                xlsx_path = os.path.join(HISTORY_DIR, f"{entry_id}.xlsx")

                cv2.imwrite(img_path, ann_after)
                with open(xlsx_path, "wb") as f:
                    f.write(excel_bytes)

                save_history_entry({
                    "id": entry_id,
                    "type": "image",
                    "timestamp": now_str,
                    "filename": uploaded_img.name,
                    "enhancement": meta["enhancement"],
                    "before_count": len(dets_before),
                    "after_count": len(dets_after),
                    "regions": reg_after,
                    "media_path": img_path,
                    "excel_path": xlsx_path,
                })
                st.success("Hasil deteksi gambar & laporan Excel berhasil disimpan ke Riwayat!")


# ------------------------------------------
# TAB 2: DETEKSI VIDEO
# ------------------------------------------
with tab_vid:
    uploaded_vid = st.file_uploader("Unggah video aktivitas Sekolah Dasar (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])

    if uploaded_vid is not None:
        start_vid = st.button("▶️ Mulai Deteksi Video & Buat Laporan", type="primary")
        metric_box = st.empty()
        frame_box = st.empty()

        if start_vid:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
                tfile.write(uploaded_vid.getvalue())
                temp_vid_path = tfile.name

            cap = cv2.VideoCapture(temp_vid_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            entry_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_vid_path = os.path.join(HISTORY_DIR, f"{entry_id}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_vid_path, fourcc, fps, (width, height))

            regions = build_regions(width, height, region_configs)
            coco_filter = [0] + list(COCO_TO_SD.keys()) if is_coco else None

            all_dets_before = []
            all_dets_after = []
            total_reg_before = {r["name"]: 0 for r in regions}
            total_reg_after = {r["name"]: 0 for r in regions}
            unique_reg_ids = {r["name"]: set() for r in regions}

            progress = st.progress(0, text="Memproses video...")
            frame_idx = 0
            tracking_active = enable_tracking

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                enhanced_frame = apply_enhancement(frame, enhance_method, brightness, contrast, clahe_clip)

                # Deteksi Sebelum Enhancement (untuk perbandingan & preview kiri)
                res_b = model.predict(frame, conf=conf_thresh, classes=coco_filter, verbose=False)
                ann_b, dets_b, reg_b, _ = process_frame_detections(
                    frame, res_b, model, is_coco, selected_labels, regions, track_mode=False
                )

                # Deteksi/Tracking Setelah Enhancement
                if tracking_active:
                    try:
                        res_a = model.track(enhanced_frame, conf=conf_thresh, classes=coco_filter, persist=True, verbose=False)
                    except (ModuleNotFoundError, ImportError):
                        tracking_active = False
                        st.warning("Library `lap` tidak tersedia di server, mode tracking dialihkan ke deteksi standar (`predict`).")
                        res_a = model.predict(enhanced_frame, conf=conf_thresh, classes=coco_filter, verbose=False)
                else:
                    res_a = model.predict(enhanced_frame, conf=conf_thresh, classes=coco_filter, verbose=False)

                ann_a, dets_a, reg_a, reg_ids_a = process_frame_detections(
                    enhanced_frame, res_a, model, is_coco, selected_labels, regions, track_mode=tracking_active
                )

                # Akumulasi data laporan
                all_dets_before.extend(dets_b)
                all_dets_after.extend(dets_a)
                for r_name in total_reg_before:
                    total_reg_before[r_name] += reg_b[r_name]
                    total_reg_after[r_name] += reg_a[r_name]
                    unique_reg_ids[r_name].update(reg_ids_a[r_name])

                writer.write(ann_a)

                # Update tampilan tiap 2 frame agar lebih ringan
                if frame_idx % 2 == 0 or frame_idx == total_frames:
                    with metric_box.container():
                        cols = st.columns(len(regions) + 1)
                        cols[0].metric("Frame", f"{frame_idx}/{total_frames}")
                        for idx_r, r in enumerate(regions):
                            r_n = r["name"]
                            cols[idx_r + 1].metric(
                                r_n,
                                f"{reg_a[r_n]} (Unik: {len(unique_reg_ids[r_n])})"
                            )
                    with frame_box.container():
                        c_left, c_right = st.columns(2)
                        with c_left:
                            st.subheader("Sebelum Enhancement")
                            st.image(cv2.cvtColor(ann_b, cv2.COLOR_BGR2RGB), use_container_width=True)
                        with c_right:
                            st.subheader(f"Setelah Enhancement ({enhance_method})")
                            st.image(cv2.cvtColor(ann_a, cv2.COLOR_BGR2RGB), use_container_width=True)
                    progress.progress(min(frame_idx / total_frames, 1.0), text=f"Memproses frame {frame_idx}/{total_frames}...")

            cap.release()
            writer.release()
            progress.empty()

            # Konversi ke H.264 agar video hasil bisa langsung diputar di browser (st.video)
            if shutil.which("ffmpeg"):
                h264_path = os.path.join(HISTORY_DIR, f"{entry_id}_h264.mp4")
                conv = subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", out_vid_path,
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", h264_path,
                    ],
                    capture_output=True,
                )
                if conv.returncode == 0 and os.path.exists(h264_path):
                    os.replace(h264_path, out_vid_path)

            # Simpan Excel & History Video otomatis
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            meta = {
                "timestamp": now_str,
                "filename": uploaded_vid.name,
                "model": model_path,
                "enhancement": f"{enhance_method} (B:{brightness}, C:{contrast})",
            }
            excel_bytes = generate_excel_report(all_dets_before, all_dets_after, total_reg_before, total_reg_after, meta)
            xlsx_path = os.path.join(HISTORY_DIR, f"{entry_id}.xlsx")
            with open(xlsx_path, "wb") as f:
                f.write(excel_bytes)

            save_history_entry({
                "id": entry_id,
                "type": "video",
                "timestamp": now_str,
                "filename": uploaded_vid.name,
                "enhancement": meta["enhancement"],
                "before_count": len(all_dets_before),
                "after_count": len(all_dets_after),
                "regions": {k: len(v) for k, v in unique_reg_ids.items()} if enable_tracking else total_reg_after,
                "media_path": out_vid_path,
                "excel_path": xlsx_path,
            })

            with metric_box.container():
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Deteksi (Sebelum)", len(all_dets_before))
                m2.metric("Total Deteksi (Setelah)", len(all_dets_after), delta=len(all_dets_after) - len(all_dets_before))
                m3.metric("Total Region Aktif", len(regions))

            with frame_box.container():
                c_left, c_right = st.columns(2)
                with c_left:
                    st.subheader("Video Asli (Diupload)")
                    st.video(uploaded_vid.getvalue())
                with c_right:
                    st.subheader(f"Video Hasil Deteksi ({enhance_method})")
                    st.video(out_vid_path)

            st.success("Video selesai diproses dan otomatis tersimpan! Untuk mengunduh video & laporan Excel, silakan buka tab **🗂️ Riwayat Deteksi**.")


# ------------------------------------------
# TAB 3: RIWAYAT DETEKSI (HISTORY)
# ------------------------------------------
with tab_hist:
    st.subheader("🗂️ Riwayat Deteksi Gambar & Video")
    history_items = load_history()

    if not history_items:
        st.info("Belum ada riwayat deteksi yang tersimpan.")
    else:
        if st.button("🗑️ Hapus Semua Riwayat"):
            clear_all_history()
            st.rerun()

        st.divider()
        for item in history_items:
            with st.container(border=True):
                col_info, col_act = st.columns([3, 1])
                with col_info:
                    icon = "🖼️" if item["type"] == "image" else "🎥"
                    st.markdown(f"**{icon} {item['filename']}** — `{item['timestamp']}`")
                    st.caption(
                        f"Enhancement: {item['enhancement']} | "
                        f"Deteksi Sebelum: **{item['before_count']}** → Setelah: **{item['after_count']}**"
                    )
                    if item.get("regions"):
                        reg_str = " • ".join([f"{k}: {v}" for k, v in item["regions"].items()])
                        st.caption(f"Region: {reg_str}")

                    # Preview media
                    if item["type"] == "image" and os.path.exists(item["media_path"]):
                        st.image(item["media_path"], width=420)
                    elif item["type"] == "video" and os.path.exists(item["media_path"]):
                        with open(item["media_path"], "rb") as vf:
                            st.download_button(
                                "⬇️ Download Video Hasil",
                                data=vf.read(),
                                file_name=f"hasil_{item['filename']}",
                                mime="video/mp4",
                                key=f"dl_vid_{item['id']}"
                            )

                with col_act:
                    if item.get("excel_path") and os.path.exists(item["excel_path"]):
                        with open(item["excel_path"], "rb") as ef:
                            st.download_button(
                                "📊 Excel",
                                data=ef.read(),
                                file_name=f"laporan_{item['id']}.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                key=f"dl_xl_{item['id']}"
                            )
                    if st.button("🗑️ Hapus", key=f"del_{item['id']}"):
                        delete_history_entry(item["id"])
                        st.rerun()

# ------------------------------------------
# TAB 4: TRAINING MODEL YOLO11
# ------------------------------------------
with tab_train:
    st.subheader("🏋️ Training Custom Dataset YOLO11")
    st.caption("Unggah dataset format YOLOv11 (.zip dari Roboflow/CVAT yang berisi data.yaml, train/, valid/).")

    uploaded_zip = st.file_uploader("Unggah Dataset (.zip)", type=["zip"])

    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    with col_t1:
        base_model = st.selectbox("Base Model", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"])
    with col_t2:
        epochs = st.number_input("Epochs", min_value=1, max_value=300, value=25, step=5)
    with col_t3:
        imgsz = st.selectbox("Image Size", [320, 416, 640], index=2)
    with col_t4:
        batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=1)

    device_opt = st.radio("Device Training", ["0 (GPU / CUDA)", "cpu"], horizontal=True)
    device_val = 0 if device_opt.startswith("0") else "cpu"
    run_name = st.text_input("Nama Folder Hasil Training", value=f"sd_train_{datetime.now().strftime('%Y%m%d_%H%M')}")

    if uploaded_zip is not None and st.button("🚀 Mulai Training YOLO11", type="primary"):
        dataset_dir = os.path.join("datasets_temp", run_name)
        os.makedirs(dataset_dir, exist_ok=True)

        with st.status("Mempersiapkan dataset & menjalankan training...", expanded=True) as status:
            st.write("📦 Mengekstrak file ZIP...")
            zip_path = os.path.join(dataset_dir, "dataset.zip")
            with open(zip_path, "wb") as f:
                f.write(uploaded_zip.read())

            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(dataset_dir)

            # Cari file data.yaml secara otomatis di dalam folder ekstrak
            yaml_files = glob.glob(os.path.join(dataset_dir, "**", "data.yaml"), recursive=True)
            if not yaml_files:
                status.update(label="Gagal: data.yaml tidak ditemukan!", state="error")
                st.error("Pastikan di dalam file .zip terdapat file `data.yaml`.")
                st.stop()

            data_yaml_path = os.path.abspath(yaml_files[0])
            st.write(f"✅ Dataset ditemukan: `{data_yaml_path}`")
            st.write(f"🔥 Memulai training `{base_model}` selama **{epochs} epochs** di `{device_val}`...")
            st.info("Pantau progress detail per-epoch di terminal PowerShell tempat Streamlit berjalan.")

            try:
                train_model = YOLO(base_model)
                results = train_model.train(
                    data=data_yaml_path,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch_size),
                    device=device_val,
                    project="runs/detect",
                    name=run_name,
                    exist_ok=True
                )

                save_dir = str(results.save_dir)
                best_pt = os.path.join(save_dir, "weights", "best.pt")

                status.update(label="Training selesai!", state="complete")
                st.success(f"Model berhasil dilatih! Lokasi model: `{best_pt}`")
                st.info("Copy path di atas ke sidebar → Pilih Model → **Custom (.pt)** untuk langsung dipakai deteksi.")

                # Tampilkan grafik hasil training & confusion matrix jika ada
                col_r1, col_r2 = st.columns(2)
                results_png = os.path.join(save_dir, "results.png")
                cm_png = os.path.join(save_dir, "confusion_matrix.png")

                if os.path.exists(results_png):
                    with col_r1:
                        st.subheader("Grafik Loss & mAP")
                        st.image(results_png, use_container_width=True)
                if os.path.exists(cm_png):
                    with col_r2:
                        st.subheader("Confusion Matrix")
                        st.image(cm_png, use_container_width=True)

                # Tombol download best.pt
                if os.path.exists(best_pt):
                    with open(best_pt, "rb") as bf:
                        st.download_button(
                            label="⬇️ Download Model (best.pt)",
                            data=bf.read(),
                            file_name=f"{run_name}_best.pt",
                            mime="application/octet-stream",
                            type="primary"
                        )

            except Exception as e:
                status.update(label="Training gagal!", state="error")
                st.error(f"Terjadi error saat training: {e}")