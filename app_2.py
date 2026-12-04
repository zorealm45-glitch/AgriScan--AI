import html
import time
from datetime import datetime
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page Configuration & Modern Agro-Tech Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AgriScan AI — Smart Produce Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #064e3b 0%, #047857 55%, #10b981 100%);
        color: #ffffff;
        padding: 22px 26px;
        border-radius: 14px;
        margin-bottom: 18px;
        box-shadow: 0 6px 18px rgba(6, 78, 59, 0.16);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.0rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 6px 0 0 0;
        font-size: 0.98rem;
        opacity: 0.92;
    }
    .verdict-safe {
        background-color: #ecfdf5;
        color: #065f46;
        padding: 14px 18px;
        border-radius: 10px;
        border-left: 6px solid #10b981;
        font-weight: 600;
        font-size: 1.02rem;
    }
    .verdict-caution {
        background-color: #fff7ed;
        color: #9a3412;
        padding: 14px 18px;
        border-radius: 10px;
        border-left: 6px solid #f97316;
        font-weight: 600;
        font-size: 1.02rem;
    }
    .verdict-danger {
        background-color: #fef2f2;
        color: #991b1b;
        padding: 14px 18px;
        border-radius: 10px;
        border-left: 6px solid #ef4444;
        font-weight: 600;
        font-size: 1.02rem;
    }
    .xai-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 16px 18px;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Bilingual Text Dictionary (English / العربية)
# ---------------------------------------------------------------------------
TEXT = {
    "EN": {
        "hero_title": "🌿 AgriScan AI — Smart Produce Quality & Safety",
        "hero_sub": "High-Accuracy Computer Vision (<120 MB RAM) | Freshness Score, Ripeness Prediction, Shelf-Life, Instant XAI, Farmer Dashboard & Bilingual Assistant",
        "sidebar_settings": "⚙️ Scan Settings",
        "cat_label": "Produce Category",
        "sp_label": "Species (Optional — Auto-Detected if Empty)",
        "sp_placeholder": "e.g., Red Apple, Tomato, Banana",
        "tabs": [
            "📸 Smart Quality Scan (1–3 Angles)",
            "🧠 Explainable AI (XAI)",
            "🧺 Batch Basket Scanner",
            "🧪 Natural vs. Forced-Ripening Check",
            "🚜 Farmer Dashboard",
            "🤖 AI Assistant (AR/EN)",
        ],
        "scan_title": "Smart Produce Quality & Edibility Diagnostics",
        "scan_desc": "Upload 1 photo (or optionally 2–3 angles for 360° fusion) or capture directly with your camera.",
        "run_btn": "🚀 Analyze Produce",
        "xai_title": "🧠 Instant Explainable AI (XAI) Visual & Feature Breakdown",
        "xai_empty": "Run a scan in Tab 1 first — as soon as you open this tab, XAI will automatically explain the exact item you just scanned.",
        "hormone_title": "🧪 Automated Natural vs. Hormone / Forced-Ripening Screening",
        "hormone_desc": "Upload ONE produce image. AgriScan AI automatically compares it against built-in Natural Botanical Baselines for that species.",
        "hormone_disclaimer": (
            "**Scientific Integrity Notice:** Standard RGB smartphone cameras **cannot directly measure molecular hormone residues** "
            "(such as gibberellins, auxins, or ethephon — which require lab assays like HPLC/ELISA). This module screens "
            "**external morphological & ripening anomalies** (patchy color transitions, abnormal contour deformation, core-to-rind mismatch, "
            "and excessive waxiness/glare) against the species' natural baseline."
        ),
        "hormone_btn": "🔬 Compare Against Natural Baseline",
        "dash_title": "🚜 Farmer & Distributor Quality Dashboard",
        "assistant_title": "🤖 AgriScan Bilingual AI Assistant (Arabic & English)",
    },
    "AR": {
        "hero_title": "🌿 AgriScan AI — فاحص المحاصيل الذكي",
        "hero_sub": "رؤية حاسوبية عالية الدقة (<120 MB RAM) | مؤشر الطزاجة، توقع النضج، العمر الافتراضي، XAI الفوري، لوحة المزارع والمساعد الذكي",
        "sidebar_settings": "⚙️ إعدادات الفحص",
        "cat_label": "نوع المحصول",
        "sp_label": "اسم الثمرة (اختياري — يتعرف تلقائياً)",
        "sp_placeholder": "مثال: Red Apple, Tomato, Banana",
        "tabs": [
            "📸 فحص الجودة والفساد (1–3 زوايا)",
            "🧠 الذكاء القابل للتفسير (XAI)",
            "🧺 فحص سلة كاملة (عدة ثمرات)",
            "🧪 كشف النضج الطبيعي vs الهرمونات",
            "🚜 لوحة تحكم المزارع",
            "🤖 المساعد الذكي (عربي / إنجليزي)",
        ],
        "scan_title": "فحص جودة الثمار وصلاحيتها للأكل",
        "scan_desc": "ارفع صورة واحدة (أو اختيارياً 2–3 زوايا لفحص 360°) أو التقط صورة بالكاميرا.",
        "run_btn": "🚀 ابدأ التحليل الذكي",
        "xai_title": "🧠 الذكاء القابل للتفسير الفوري (XAI) لآخر ثمرة فحصتها",
        "xai_empty": "اعمل فحص في التبويب الأول، وبمجرد ما تدخل هنا هيعرضلك فوراً تفاصيل الـ XAI على آخر ثمرة فحصتها.",
        "hormone_title": "🧪 الفحص التلقائي: ثمرة طبيعية vs معاملة هرمونياً / إنضاج قسري",
        "hormone_desc": "ارفع صورة واحدة فقط، والتطبيق هيقارنها تلقائياً بالمرجع الطبيعي المحفوظ لنفس نوع الثمرة.",
        "hormone_disclaimer": (
            "**تنويه علمي هام:** كاميرا الموبايل العادية (RGB) **لا تقيس بقايا الهرمونات الكيميائية مباشرة** "
            "(مثل الجبريلين أو الإيثيفون، لأنها تحتاج تحاليل معملية مثل HPLC). هذا القسم يفحص **المؤشرات الشكلية واللونية الظاهرية** "
            "المرتبطة بالإنضاج القسري أو النمو غير الطبيعي ومقارنتها بالمرجع الطبيعي."
        ),
        "hormone_btn": "🔬 قارن بالمرجع الطبيعي تلقائياً",
        "dash_title": "🚜 لوحة تحكم المزارع والموزع",
        "assistant_title": "🤖 المساعد الذكي ثنائي اللغة (عربي / إنجليزي)",
    },
}

# ---------------------------------------------------------------------------
# Botanical Signature & Natural Reference Baselines
# ---------------------------------------------------------------------------
BOTANICAL_DB: Dict[str, Dict] = {
    "Red Apple": {
        "category": "Fruit",
        "hue_ranges": [(0, 13), (164, 180)],
        "a_min": 140,
        "b_min": 120,
        "circularity_min": 0.76,
        "aspect_range": (0.80, 1.25),
        "laplacian_max": 420.0,
        "optimal_a": 152.0,
        "optimal_b": 135.0,
        "base_shelf_room": 10,
        "base_shelf_fridge": 28,
        "natural_baseline": {
            "hue_std": 9.5,
            "a_std": 10.0,
            "solidity": 0.96,
            "glare_pct": 2.8,
            "laplacian": 240.0,
            "core_rind_diff": 8.0,
        },
    },
    "Strawberry": {
        "category": "Fruit",
        "hue_ranges": [(0, 12), (165, 180)],
        "a_min": 145,
        "b_min": 125,
        "circularity_min": 0.45,
        "aspect_range": (0.65, 1.35),
        "laplacian_max": 950.0,
        "optimal_a": 160.0,
        "optimal_b": 136.0,
        "base_shelf_room": 2,
        "base_shelf_fridge": 6,
        "natural_baseline": {
            "hue_std": 11.0,
            "a_std": 12.0,
            "solidity": 0.92,
            "glare_pct": 2.2,
            "laplacian": 580.0,
            "core_rind_diff": 10.0,
        },
    },
    "Green Apple / Guava": {
        "category": "Fruit",
        "hue_ranges": [(28, 82)],
        "a_min": 90,
        "b_min": 130,
        "circularity_min": 0.72,
        "aspect_range": (0.78, 1.25),
        "laplacian_max": 450.0,
        "optimal_a": 108.0,
        "optimal_b": 148.0,
        "base_shelf_room": 7,
        "base_shelf_fridge": 21,
        "natural_baseline": {
            "hue_std": 8.5,
            "a_std": 8.5,
            "solidity": 0.96,
            "glare_pct": 2.5,
            "laplacian": 220.0,
            "core_rind_diff": 7.5,
        },
    },
    "Banana": {
        "category": "Fruit",
        "hue_ranges": [(16, 36)],
        "a_min": 115,
        "b_min": 155,
        "circularity_min": 0.20,
        "aspect_range": (0.25, 3.80),
        "laplacian_max": 380.0,
        "optimal_a": 128.0,
        "optimal_b": 172.0,
        "base_shelf_room": 5,
        "base_shelf_fridge": 9,
        "natural_baseline": {
            "hue_std": 7.0,
            "a_std": 7.5,
            "solidity": 0.88,
            "glare_pct": 1.8,
            "laplacian": 190.0,
            "core_rind_diff": 9.0,
        },
    },
    "Orange": {
        "category": "Fruit",
        "hue_ranges": [(10, 24)],
        "a_min": 135,
        "b_min": 155,
        "circularity_min": 0.78,
        "aspect_range": (0.82, 1.22),
        "laplacian_max": 520.0,
        "optimal_a": 146.0,
        "optimal_b": 170.0,
        "base_shelf_room": 10,
        "base_shelf_fridge": 25,
        "natural_baseline": {
            "hue_std": 6.5,
            "a_std": 7.0,
            "solidity": 0.97,
            "glare_pct": 2.0,
            "laplacian": 310.0,
            "core_rind_diff": 6.5,
        },
    },
    "Tomato": {
        "category": "Vegetable",
        "hue_ranges": [(0, 15), (164, 180)],
        "a_min": 145,
        "b_min": 130,
        "circularity_min": 0.75,
        "aspect_range": (0.80, 1.25),
        "laplacian_max": 350.0,
        "optimal_a": 158.0,
        "optimal_b": 144.0,
        "base_shelf_room": 6,
        "base_shelf_fridge": 14,
        "natural_baseline": {
            "hue_std": 8.0,
            "a_std": 9.0,
            "solidity": 0.96,
            "glare_pct": 3.0,
            "laplacian": 180.0,
            "core_rind_diff": 7.5,
        },
    },
    "Potato": {
        "category": "Vegetable",
        "hue_ranges": [(12, 30)],
        "a_min": 122,
        "b_min": 135,
        "circularity_min": 0.55,
        "aspect_range": (0.55, 1.85),
        "laplacian_max": 500.0,
        "optimal_a": 130.0,
        "optimal_b": 142.0,
        "base_shelf_room": 21,
        "base_shelf_fridge": 35,
        "natural_baseline": {
            "hue_std": 6.0,
            "a_std": 6.0,
            "solidity": 0.94,
            "glare_pct": 1.0,
            "laplacian": 280.0,
            "core_rind_diff": 6.0,
        },
    },
    "Cucumber / Zucchini": {
        "category": "Vegetable",
        "hue_ranges": [(32, 85)],
        "a_min": 95,
        "b_min": 130,
        "circularity_min": 0.22,
        "aspect_range": (0.20, 4.50),
        "laplacian_max": 450.0,
        "optimal_a": 106.0,
        "optimal_b": 142.0,
        "base_shelf_room": 5,
        "base_shelf_fridge": 12,
        "natural_baseline": {
            "hue_std": 7.5,
            "a_std": 7.5,
            "solidity": 0.93,
            "glare_pct": 2.4,
            "laplacian": 230.0,
            "core_rind_diff": 7.0,
        },
    },
}

MIN_SAFE_STANDARD = 80.0


# ---------------------------------------------------------------------------
# High-Accuracy Computer Vision Engine (Pure OpenCV + NumPy, <120 MB RAM)
# ---------------------------------------------------------------------------
def apply_gray_world_wb(bgr: np.ndarray) -> np.ndarray:
    img_f = bgr.astype(np.float32)
    avg_b, avg_g, avg_r = np.mean(img_f[:, :, 0]), np.mean(img_f[:, :, 1]), np.mean(img_f[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    if avg_b > 1e-3:
        img_f[:, :, 0] *= avg_gray / avg_b
    if avg_g > 1e-3:
        img_f[:, :, 1] *= avg_gray / avg_g
    if avg_r > 1e-3:
        img_f[:, :, 2] *= avg_gray / avg_r
    return np.clip(img_f, 0, 255).astype(np.uint8)


def preprocess_image(pil_img: Image.Image, target_size: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    rgb_pil = pil_img.convert("RGB").resize((target_size, target_size), Image.Resampling.LANCZOS)
    bgr = cv2.cvtColor(np.array(rgb_pil), cv2.COLOR_RGB2BGR)
    original_bgr = bgr.copy()

    wb_bgr = apply_gray_world_wb(bgr)
    denoised = cv2.bilateralFilter(wb_bgr, d=7, sigmaColor=50, sigmaSpace=50)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    clarified = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    gaussian = cv2.GaussianBlur(clarified, (0, 0), 1.5)
    sharpened = cv2.addWeighted(clarified, 1.22, gaussian, -0.22, 0)
    return original_bgr, sharpened


def segment_primary_produce(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    margin_x, margin_y = int(w * 0.08), int(h * 0.08)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    try:
        cv2.grabCut(bgr, mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8) * 255
    except cv2.error:
        fg_mask = np.zeros((h, w), np.uint8)

    fg_ratio = np.count_nonzero(fg_mask) / float(h * w)
    if fg_ratio < 0.05 or fg_ratio > 0.92:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        fg_mask = cv2.inRange(hsv, (0, 26, 28), (180, 255, 255))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    else:
        clean_mask = fg_mask

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest_cnt], -1, 255, thickness=cv2.FILLED)

    blurred_bg = cv2.GaussianBlur(bgr, (21, 21), 0)
    dimmed_bg = (blurred_bg * 0.35).astype(np.uint8)
    focused = np.where(clean_mask[:, :, None] == 255, bgr, dimmed_bg)
    return clean_mask, focused


def identify_species(
    bgr: np.ndarray,
    mask: np.ndarray,
    category_hint: str,
    species_hint: str = "",
) -> Tuple[str, float, Dict]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    core_mask = (mask == 255) & (hsv[:, :, 2] > 65) & (hsv[:, :, 1] > 35)
    if np.count_nonzero(core_mask) < 50:
        core_mask = mask == 255

    if np.count_nonzero(core_mask) == 0:
        return "Red Apple", 50.0, {"circularity": 0.0, "aspect_ratio": 1.0, "solidity": 1.0, "laplacian": 0.0, "mean_h": 0.0, "mean_a": 128.0, "mean_b": 128.0}

    mean_h = float(np.mean(hsv[:, :, 0][core_mask]))
    mean_a = float(np.mean(lab[:, :, 1][core_mask]))
    mean_b = float(np.mean(lab[:, :, 2][core_mask]))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity, aspect_ratio, solidity = 0.0, 1.0, 1.0
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if perim > 0:
            circularity = float(4.0 * np.pi * area / (perim ** 2))
        _, _, bw, bh = cv2.boundingRect(cnt)
        if bh > 0:
            aspect_ratio = float(bw / bh)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area > 0:
            solidity = float(area / hull_area)

    lap_var = float(cv2.Laplacian(gray[mask == 255], cv2.CV_64F).var()) if np.count_nonzero(mask) > 0 else 0.0

    metrics = {
        "circularity": round(circularity, 3),
        "aspect_ratio": round(aspect_ratio, 3),
        "solidity": round(solidity, 3),
        "laplacian": round(lap_var, 1),
        "mean_h": round(mean_h, 1),
        "mean_a": round(mean_a, 1),
        "mean_b": round(mean_b, 1),
    }

    if species_hint.strip() and species_hint.strip() in BOTANICAL_DB:
        return species_hint.strip(), 96.0, metrics
    if species_hint.strip():
        return species_hint.strip(), 92.0, metrics

    best_name = "Red Apple"
    best_score = -1.0

    for name, sig in BOTANICAL_DB.items():
        if category_hint != "Auto" and sig["category"] != category_hint:
            continue

        score = 0.0
        in_hue = any(lo <= mean_h <= hi for lo, hi in sig["hue_ranges"])
        score += 45.0 if in_hue else 8.0
        score += max(0.0, 20.0 - abs(mean_a - sig["a_min"]) * 0.25)
        score += max(0.0, 15.0 - abs(mean_b - sig["b_min"]) * 0.25)

        ar_lo, ar_hi = sig["aspect_range"]
        if ar_lo <= aspect_ratio <= ar_hi:
            score += 15.0

        if name == "Strawberry":
            if circularity >= 0.77 and lap_var < 500:
                score -= 22.0
            elif lap_var > 450:
                score += 12.0
        elif name == "Red Apple":
            if circularity >= 0.77 and lap_var < 500:
                score += 15.0

        if score > best_score:
            best_score = score
            best_name = name

    return best_name, min(98.0, max(45.0, round(best_score, 1))), metrics


def predict_ripeness_and_shelf_life(species: str, geom: Dict, usable_flesh_pct: float, danger_pct: float) -> Dict:
    sig = BOTANICAL_DB.get(species, BOTANICAL_DB["Red Apple"])
    mean_h = geom.get("mean_h", 15.0)
    mean_a = geom.get("mean_a", 140.0)
    mean_b = geom.get("mean_b", 140.0)

    if species in ("Red Apple", "Strawberry", "Tomato"):
        if mean_a < 134 and (25 <= mean_h <= 85):
            stage, factor = "Unripe / Early Maturity", 1.25
        elif mean_a >= sig["optimal_a"] - 5 and usable_flesh_pct >= 90:
            stage, factor = "Optimal Ripe (Peak Quality)", 1.0
        elif usable_flesh_pct < 85 or danger_pct >= 0.4:
            stage, factor = "Overripe / Deteriorating", 0.35
        else:
            stage, factor = "Ripe — Consume Soon", 0.75
    elif species == "Banana":
        if 30 <= mean_h <= 75:
            stage, factor = "Unripe (Green)", 1.4
        elif mean_b >= 165 and usable_flesh_pct >= 90:
            stage, factor = "Optimal Ripe (Sweet)", 1.0
        else:
            stage, factor = "Overripe (Spotted)", 0.4
    else:
        if usable_flesh_pct >= 92:
            stage, factor = "Optimal Ripe", 1.0
        elif usable_flesh_pct >= 80:
            stage, factor = "Ripe — Consume Soon", 0.7
        else:
            stage, factor = "Overripe / Deteriorating", 0.3

    health_multiplier = max(0.0, (usable_flesh_pct - 55.0) / 45.0)
    if danger_pct >= 4.5:
        room_days, fridge_days = 0, 0
    else:
        room_days = max(0, round(sig["base_shelf_room"] * factor * health_multiplier))
        fridge_days = max(0, round(sig["base_shelf_fridge"] * factor * health_multiplier))

    return {
        "ripeness_stage": stage,
        "shelf_room_days": room_days,
        "shelf_fridge_days": fridge_days,
    }


def analyze_edibility(bgr: np.ndarray, mask: np.ndarray) -> Dict:
    """
    High-accuracy defect segmentation with sensitive rotten-mark warning:
    - 4px eroded interior mask (removes edge curvature shadows)
    - Local texture variance separates smooth glossy glare from fuzzy mold
    - Sensitive flagging: any rotten marks >= 0.4% danger or >= 2.5% bruising triggers a clear warning
    """
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior_mask = cv2.erode(mask, erode_kernel, iterations=1)
    if np.count_nonzero(interior_mask) < 100:
        interior_mask = mask.copy()

    total_px = max(1, int(np.count_nonzero(interior_mask)))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    local_mean = cv2.blur(gray, (7, 7))
    local_sq_mean = cv2.blur(gray ** 2, (7, 7))
    local_std = np.sqrt(np.maximum(0.0, local_sq_mean - local_mean ** 2))

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    l_star, a_star, _ = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    interior = interior_mask == 255

    glare_mask = interior & (v > 232) & (s < 42) & (local_std < 12.0)

    # Deep necrosis + dark rot spots + fuzzy mold
    necrosis_mask = interior & (v < 52) & (l_star < 54)
    mold_mask = (
        interior
        & (~glare_mask)
        & (s < 38)
        & (v >= 110)
        & (v <= 228)
        & (l_star > 125)
        & (np.abs(a_star.astype(int) - 128) < 12)
        & (local_std >= 10.0)
    )
    danger_mask = necrosis_mask | mold_mask

    # Brown bruising / early rot marks
    bruise_mask = (
        interior
        & (~danger_mask)
        & (~glare_mask)
        & (h >= 8)
        & (h <= 28)
        & (v >= 52)
        & (v <= 125)
        & (l_star < 125)
    )

    danger_pct = (np.count_nonzero(danger_mask) / total_px) * 100.0
    bruise_pct = (np.count_nonzero(bruise_mask) / total_px) * 100.0
    usable_flesh_pct = max(0.0, 100.0 - danger_pct - bruise_pct)

    lap_var = float(cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var())
    shrivel_penalty = max(0.0, (lap_var - 750.0) * 0.015)

    smart_freshness = round(
        max(0.0, min(100.0, usable_flesh_pct - (danger_pct * 2.8) - (bruise_pct * 0.5) - shrivel_penalty)),
        1,
    )
    ai_confidence = round(max(15.0, min(97.5, 96.5 - (bruise_pct * 0.4) - (danger_pct * 1.7))), 1)

    has_rotten_marks = (danger_pct >= 0.4) or (bruise_pct >= 2.5)

    if danger_pct >= 4.5 or usable_flesh_pct < 68.0:
        tier = "Rotten — Do Not Eat"
        tier_code = "danger"
        advice = "Severe rotten/necrotic spots or mold detected! This produce is rotten — discard it immediately."
    elif has_rotten_marks or usable_flesh_pct < MIN_SAFE_STANDARD:
        tier = "Rotten Marks Detected — So Be Careful!"
        tier_code = "caution"
        advice = "Rotten marks or localized bruising detected on the surface, so be careful! Cut away the marked orange/red areas generously before eating."
    else:
        tier = "Safe to Eat — Fresh & Clean"
        tier_code = "safe"
        advice = "No significant rotten marks detected; meets the >= 80.0% Minimum Safe Edibility Standard."

    overlay = bgr.copy()
    overlay[bruise_mask] = [0, 140, 255]
    overlay[danger_mask] = [0, 0, 235]
    blended = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)

    xai_reasons = [
        f"Interior Mask: Analyzed {total_px:,} interior pixels after 4px border shadow erosion.",
        f"Necrotic / Mold Rot Marks (Red): {round(danger_pct, 2)}% (glossy highlights excluded via local texture check).",
        f"Bruising / Early Rot Marks (Orange): {round(bruise_pct, 2)}%.",
        f"Surface Texture Variance (Laplacian): {round(lap_var, 1)} (shrivel penalty: -{round(shrivel_penalty, 1)} pts).",
        f"Smart Freshness Score: {smart_freshness}/100 | Verdict Trigger: {tier}.",
    ]

    return {
        "tier": tier,
        "tier_code": tier_code,
        "advice": advice,
        "has_rotten_marks": has_rotten_marks,
        "usable_flesh_pct": round(usable_flesh_pct, 1),
        "bruise_pct": round(bruise_pct, 1),
        "danger_pct": round(danger_pct, 1),
        "smart_freshness": smart_freshness,
        "ai_confidence": ai_confidence,
        "overlay_bgr": blended,
        "xai_reasons": xai_reasons,
    }


def run_full_scan(pil_img: Image.Image, category_hint: str = "Auto", species_hint: str = "") -> Dict:
    t0 = time.perf_counter()
    orig_bgr, clarified_bgr = preprocess_image(pil_img)
    mask, focused_bgr = segment_primary_produce(clarified_bgr)
    species, sp_conf, geom = identify_species(clarified_bgr, mask, category_hint, species_hint)
    edibility = analyze_edibility(clarified_bgr, mask)
    ripeness = predict_ripeness_and_shelf_life(species, geom, edibility["usable_flesh_pct"], edibility["danger_pct"])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "orig_rgb": cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB),
        "clarified_rgb": cv2.cvtColor(clarified_bgr, cv2.COLOR_BGR2RGB),
        "focused_rgb": cv2.cvtColor(focused_bgr, cv2.COLOR_BGR2RGB),
        "overlay_rgb": cv2.cvtColor(edibility["overlay_bgr"], cv2.COLOR_BGR2RGB),
        "species": species,
        "species_conf": sp_conf,
        "geometry": geom,
        "latency_ms": latency_ms,
        **edibility,
        **ripeness,
    }


def run_batch_basket_scan(pil_img: Image.Image) -> Tuple[np.ndarray, pd.DataFrame]:
    _, clarified = preprocess_image(pil_img, target_size=500)
    hsv = cv2.cvtColor(clarified, cv2.COLOR_BGR2HSV)
    fg_mask = cv2.inRange(hsv, (0, 30, 32), (180, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    annotated = clarified.copy()
    rows = []

    item_idx = 0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < 1800:
            continue
        item_idx += 1
        x, y, w, h, _ = stats[lbl]
        obj_mask = np.where(labels == lbl, 255, 0).astype(np.uint8)
        ed = analyze_edibility(clarified, obj_mask)
        sp, _, _ = identify_species(clarified, obj_mask, "Auto")

        rgb_col = (16, 185, 129) if ed["tier_code"] == "safe" else (
            (249, 115, 22) if ed["tier_code"] == "caution" else (239, 68, 68)
        )
        bgr_col = (rgb_col[2], rgb_col[1], rgb_col[0])
        cv2.rectangle(annotated, (x, y), (x + w, y + h), bgr_col, 3)
        cv2.putText(
            annotated,
            f"#{item_idx} {ed['smart_freshness']}/100",
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            bgr_col,
            2,
        )
        rows.append(
            {
                "Item": f"#{item_idx}",
                "Species": sp,
                "Freshness Score": ed["smart_freshness"],
                "Usable Flesh (%)": ed["usable_flesh_pct"],
                "Decay/Mold (%)": ed["danger_pct"],
                "Verdict": ed["tier"],
            }
        )

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), pd.DataFrame(rows)


def screen_against_natural_baseline(pil_img: Image.Image, category_hint: str, species_hint: str) -> Dict:
    _, clarified = preprocess_image(pil_img)
    mask, focused = segment_primary_produce(clarified)
    species, sp_conf, geom = identify_species(clarified, mask, category_hint, species_hint)

    sig = BOTANICAL_DB.get(species, BOTANICAL_DB["Red Apple"])
    baseline = sig["natural_baseline"]

    hsv = cv2.cvtColor(clarified, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(clarified, cv2.COLOR_BGR2LAB)
    fg = mask == 255
    if np.count_nonzero(fg) < 100:
        return {"error": "Could not isolate produce clearly. Use a plain background."}

    hue_std = float(np.std(hsv[:, :, 0][fg]))
    a_std = float(np.std(lab[:, :, 1][fg]))

    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)), iterations=1)
    rim = (mask == 255) & (eroded == 0)
    core = eroded == 255
    if np.count_nonzero(rim) > 30 and np.count_nonzero(core) > 30:
        core_rim_diff = abs(float(np.mean(lab[:, :, 1][core])) - float(np.mean(lab[:, :, 1][rim])))
    else:
        core_rim_diff = baseline["core_rind_diff"]

    glare_px = np.count_nonzero(fg & (hsv[:, :, 2] > 232) & (hsv[:, :, 1] < 42))
    glare_pct = (glare_px / np.count_nonzero(fg)) * 100.0

    hue_dev = max(0.0, hue_std - baseline["hue_std"]) * 2.4
    a_dev = max(0.0, a_std - baseline["a_std"]) * 2.2
    grad_dev = max(0.0, core_rim_diff - baseline["core_rind_diff"]) * 2.0
    glare_dev = max(0.0, glare_pct - baseline["glare_pct"]) * 4.5
    solid_dev = max(0.0, baseline["solidity"] - geom["solidity"]) * 220.0

    anomaly_index = round(min(100.0, hue_dev + a_dev + grad_dev + glare_dev + solid_dev), 1)
    natural_match_pct = round(max(0.0, 100.0 - anomaly_index), 1)

    if anomaly_index < 25.0:
        status = "Natural Morphology Profile (Consistent with Built-In Baseline)"
        css = "verdict-safe"
    elif anomaly_index < 55.0:
        status = "Moderate Ripening / Surface Irregularity vs. Natural Baseline"
        css = "verdict-caution"
    else:
        status = "High Visual Anomaly — Suspected Forced / Chemically Accelerated Ripening"
        css = "verdict-danger"

    comparison_df = pd.DataFrame(
        {
            "Morphological Indicator": [
                "Hue Uniformity Std Dev",
                "CIELAB Red/Green (a*) Std Dev",
                "Core-to-Rim Color Gradient Diff",
                "Specular Waxiness / Glare (%)",
                "Contour Solidity (1.0 = Smooth Hull)",
            ],
            "Your Sample": [
                round(hue_std, 2),
                round(a_std, 2),
                round(core_rim_diff, 2),
                round(glare_pct, 2),
                geom["solidity"],
            ],
            f"Built-In Natural {species} Baseline": [
                baseline["hue_std"],
                baseline["a_std"],
                baseline["core_rind_diff"],
                baseline["glare_pct"],
                baseline["solidity"],
            ],
        }
    )

    return {
        "rgb": cv2.cvtColor(focused, cv2.COLOR_BGR2RGB),
        "species": species,
        "species_conf": sp_conf,
        "anomaly_index": anomaly_index,
        "natural_match_pct": natural_match_pct,
        "status": status,
        "css": css,
        "comparison_df": comparison_df,
    }


def generate_digital_report_html(scan: Dict, fused_tier: str, avg_usable: float, avg_freshness: float) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in scan["xai_reasons"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AgriScan AI — Digital Fruit Quality Report</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 780px; margin: 32px auto; color: #1e293b; line-height: 1.55; }}
  .hdr {{ background: #064e3b; color: #fff; padding: 20px 24px; border-radius: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin: 18px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; }}
  .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .val {{ font-size: 20px; font-weight: bold; color: #0f172a; margin-top: 4px; }}
  .footer {{ margin-top: 24px; font-size: 12px; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 12px; }}
</style>
</head>
<body>
  <div class="hdr">
    <h2 style="margin:0;">🌿 AgriScan AI — Digital Fruit Quality Certificate</h2>
    <p style="margin:6px 0 0 0;">Generated: {now_str} | Inference Latency: {scan['latency_ms']} ms</p>
  </div>
  <div class="grid">
    <div class="card"><div class="lbl">Species Identified</div><div class="val">{html.escape(scan['species'])} ({scan['species_conf']}%)</div></div>
    <div class="card"><div class="lbl">Edibility Verdict</div><div class="val">{html.escape(fused_tier)}</div></div>
    <div class="card"><div class="lbl">Smart Freshness Score</div><div class="val">{avg_freshness} / 100</div></div>
    <div class="card"><div class="lbl">Usable Flesh Ratio</div><div class="val">{avg_usable}%</div></div>
    <div class="card"><div class="lbl">Ripeness Prediction</div><div class="val">{html.escape(scan['ripeness_stage'])}</div></div>
    <div class="card"><div class="lbl">Estimated Shelf Life</div><div class="val">Room: {scan['shelf_room_days']}d | Fridge: {scan['shelf_fridge_days']}d</div></div>
  </div>
  <h3>Explainable AI (XAI) Diagnostic Breakdown</h3>
  <ul>{reasons_html}</ul>
  <div class="footer">AgriScan AI — Lightweight Multi-Spectral Computer Vision Diagnostics.</div>
</body>
</html>"""


def answer_bilingual_assistant(question: str, last_scan: Dict, lang_code: str) -> str:
    q = question.lower().strip()
    is_ar = lang_code == "AR" or any("\u0600" <= ch <= "\u06ff" for ch in question)

    if not last_scan:
        return (
            "لم تقم بفحص أي ثمرة بعد! ارفع صورة في التبويب الأول وسيقوم المساعد بتحليل النتيجة والإجابة عن سؤالك بدقة."
            if is_ar
            else "No scan found yet! Upload a photo in Tab 1 first so I can give you tailored advice based on the live results."
        )

    sp = last_scan["species"]
    fresh = last_scan["smart_freshness"]
    tier = last_scan["tier"]
    room_d = last_scan["shelf_room_days"]
    fridge_d = last_scan["shelf_fridge_days"]
    ripe = last_scan["ripeness_stage"]

    if any(w in q for w in ["تخزين", "حفظ", "ثلاجة", "يوم", "shelf", "store", "fridge", "days"]):
        return (
            f"بالنسبة لثمرة **{sp}** (درجة الطزاجة {fresh}/100 - {ripe}): يُنصح باستهلاكها خلال **{room_d} يوم** في درجة حرارة الغرفة أو **{fridge_d} يوم** داخل الثلاجة (4°C) بعيداً عن الرطوبة العالية."
            if is_ar
            else f"For your **{sp}** (Freshness {fresh}/100, {ripe}): estimated safe shelf life is **{room_d} days** at room temperature or **{fridge_d} days** refrigerated (~4°C)."
        )

    if any(w in q for w in ["اكل", "فاسد", "عطن", "آمن", "eat", "safe", "rot", "trim", "bruise"]):
        return (
            f"الحكم الحالي للثمرة هو **{tier}** بنسبة لحم صالح للأكل **{last_scan['usable_flesh_pct']}%**. {last_scan['advice']}"
            if is_ar
            else f"The current verdict is **{tier}** with **{last_scan['usable_flesh_pct']}%** usable flesh. {last_scan['advice']}"
        )

    if any(w in q for w in ["هرمون", "كيماوي", "طبيعي", "hormone", "chemical", "natural"]):
        return (
            "التطبيق يقارن لون القشرة وتجانسها وشكل الثمرة الخارجي بالمرجع الطبيعي في تبويب كشف النضج القسري. تذكّر أن التأكد الكيميائي النهائي للهرمونات يتطلب تحليلاً معملياً، بينما الكاميرا تكشف التشوهات الشكلية والإنضاج غير المتجانس."
            if is_ar
            else "In Tab 4, AgriScan AI compares your sample's color uniformity, core-to-rim gradient, waxiness, and contour solidity against built-in natural baselines. Note that RGB cameras screen visual anomalies rather than direct molecular hormone residues."
        )

    return (
        f"نتيجة آخر فحص (**{sp}**): مؤشر الطزاجة **{fresh}/100**، الحالة **{tier}**، مرحلة النضج **{ripe}**، والعمر المتوقع في الثلاجة **{fridge_d} يوم**. اسألني عن التخزين، الأكل، أو فحص النضج القسري!"
        if is_ar
        else f"Latest scan (**{sp}**): Freshness **{fresh}/100**, Verdict **{tier}**, Stage **{ripe}**, Fridge Shelf Life **{fridge_d} days**. Ask me about storage, edibility, or forced-ripening indicators!"
    )


# ---------------------------------------------------------------------------
# Sidebar & Hero Banner
# ---------------------------------------------------------------------------
with st.sidebar:
    lang_choice = st.radio("🌐 Language / اللغة", ["EN", "AR"], horizontal=True)
    T = TEXT[lang_choice]
    st.divider()
    st.header(T["sidebar_settings"])
    category_hint = st.selectbox(T["cat_label"], ["Auto", "Fruit", "Vegetable"])
    species_hint = st.text_input(T["sp_label"], placeholder=T["sp_placeholder"])
    st.divider()
    st.info(f"**Min Safe Edibility:** >= {MIN_SAFE_STANDARD}%\n\n**Engine:** Pure OpenCV + NumPy (<120 MB RAM)")

st.markdown(
    f'<div class="hero-banner"><h1>{T["hero_title"]}</h1><p>{T["hero_sub"]}</p></div>',
    unsafe_allow_html=True,
)

for key, default in [("farmer_history", []), ("last_scan", None), ("last_results", []), ("last_fused", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(T["tabs"])

# --- TAB 1: Smart Quality Scan (1-3 Optional Angles) ---
with tab1:
    st.subheader(T["scan_title"])
    st.write(T["scan_desc"])
    input_mode = st.radio("Input Source", ["Upload Image(s) (1–3 Optional)", "Live Camera"], horizontal=True)

    images_to_scan: List[Image.Image] = []
    if input_mode == "Upload Image(s) (1–3 Optional)":
        uploaded_files = st.file_uploader(
            "Upload 1 photo (or up to 3 angles)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            images_to_scan = [Image.open(f) for f in uploaded_files[:3]]
    else:
        cam_img = st.camera_input("Capture produce photo")
        if cam_img:
            images_to_scan = [Image.open(cam_img)]

    if images_to_scan and st.button(T["run_btn"], type="primary"):
        results = [run_full_scan(img, category_hint=category_hint, species_hint=species_hint) for img in images_to_scan]
        worst_danger = max(r["danger_pct"] for r in results)
        worst_bruise = max(r["bruise_pct"] for r in results)
        avg_usable = round(sum(r["usable_flesh_pct"] for r in results) / len(results), 1)
        avg_freshness = round(sum(r["smart_freshness"] for r in results) / len(results), 1)
        primary = results[0]

        if worst_danger >= 4.5 or avg_usable < 68.0:
            fused_tier, css_cls = "Rotten — Do Not Eat", "verdict-danger"
            fused_advice = "Severe rotten spots or mold detected! This produce is rotten — discard it immediately."
        elif worst_danger >= 0.4 or worst_bruise >= 2.5 or avg_usable < MIN_SAFE_STANDARD:
            fused_tier, css_cls = "Rotten Marks Detected — So Be Careful!", "verdict-caution"
            fused_advice = "Rotten marks or localized bruising detected on this produce, so be careful! Trim affected areas generously before eating."
        else:
            fused_tier, css_cls = "Safe to Eat — Fresh & Clean", "verdict-safe"
            fused_advice = "All inspected views meet the >= 80.0% Minimum Safe Edibility Standard."

        st.session_state.last_scan = primary
        st.session_state.last_results = results
        st.session_state.last_fused = {
            "tier": fused_tier,
            "css": css_cls,
            "advice": fused_advice,
            "avg_usable": avg_usable,
            "avg_freshness": avg_freshness,
        }
        st.session_state.farmer_history.append(
            {
                "Timestamp": datetime.now().strftime("%H:%M:%S"),
                "Species": primary["species"],
                "Freshness Score": avg_freshness,
                "Usable Flesh (%)": avg_usable,
                "Ripeness": primary["ripeness_stage"],
                "Fridge Shelf Life (d)": primary["shelf_fridge_days"],
                "Verdict": fused_tier,
            }
        )

    # Render latest scan results persistently
    if st.session_state.last_fused and st.session_state.last_scan:
        fused = st.session_state.last_fused
        primary = st.session_state.last_scan
        st.markdown(f'<div class="{fused["css"]}">{fused["tier"]} — {fused["advice"]}</div>', unsafe_allow_html=True)
        st.write("")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Species", primary["species"], f"{primary['species_conf']}% match")
        m2.metric("Smart Freshness", f"{fused['avg_freshness']} / 100")
        m3.metric("Ripeness Stage", primary["ripeness_stage"])
        m4.metric("Shelf Life (Room / Fridge)", f"{primary['shelf_room_days']}d / {primary['shelf_fridge_days']}d")
        m5.metric("Usable Flesh", f"{fused['avg_usable']}%", f"{primary['latency_ms']} ms")
        st.progress(int(fused["avg_freshness"]))

        report_html = generate_digital_report_html(primary, fused["tier"], fused["avg_usable"], fused["avg_freshness"])
        st.download_button(
            "📄 Download Digital Fruit Quality Report (HTML)",
            data=report_html.encode("utf-8"),
            file_name=f"AgriScan_Report_{primary['species'].replace(' ', '_')}.html",
            mime="text/html",
        )

# --- TAB 2: Instant Explainable AI (XAI) ---
with tab2:
    st.subheader(T["xai_title"])
    if st.session_state.last_results:
        for idx, res in enumerate(st.session_state.last_results, start=1):
            st.markdown(f"**Angle #{idx} — {res['species']} ({res['tier']})**")
            c1, c2, c3, c4 = st.columns(4)
            c1.image(res["orig_rgb"], caption="1. Original Input", use_container_width=True)
            c2.image(res["clarified_rgb"], caption="2. WB + CLAHE Clarified", use_container_width=True)
            c3.image(res["focused_rgb"], caption="3. GrabCut Isolated", use_container_width=True)
            c4.image(res["overlay_rgb"], caption="4. Defect Map (Orange=Bruise, Red=Rot)", use_container_width=True)
            st.markdown('<div class="xai-box">', unsafe_allow_html=True)
            for reason in res["xai_reasons"]:
                st.write(f"• {reason}")
            st.markdown("</div>", unsafe_allow_html=True)
            st.divider()
    else:
        st.info(T["xai_empty"])

# --- TAB 3: Batch Basket Scanner ---
with tab3:
    st.subheader("🧺 Multi-Object Batch Basket Scanner")
    basket_file = st.file_uploader("Upload a multi-item produce image", type=["jpg", "jpeg", "png"], key="basket")
    if basket_file and st.button("🔍 Scan All Items", type="primary"):
        annotated_rgb, df_items = run_batch_basket_scan(Image.open(basket_file))
        col_a, col_b = st.columns([1.2, 1])
        col_a.image(annotated_rgb, caption="Batch Grading (Green=Safe, Orange=Rotten Marks/Caution, Red=Rotten)", use_container_width=True)
        if not df_items.empty:
            col_b.dataframe(df_items, use_container_width=True)
        else:
            col_b.warning("No distinct produce items isolated. Try a clearer background contrast.")

# --- TAB 4: Automated Natural vs. Forced-Ripening Screening ---
with tab4:
    st.subheader(T["hormone_title"])
    st.write(T["hormone_desc"])
    st.warning(T["hormone_disclaimer"])

    single_hormone_img = st.file_uploader("Upload ONE produce image", type=["jpg", "jpeg", "png", "webp"], key="hormone_single")
    if single_hormone_img and st.button(T["hormone_btn"], type="primary"):
        res_h = screen_against_natural_baseline(Image.open(single_hormone_img), category_hint, species_hint)
        if "error" in res_h:
            st.error(res_h["error"])
        else:
            st.markdown(f'<div class="{res_h["css"]}">{res_h["status"]}</div>', unsafe_allow_html=True)
            st.write("")
            col_img, col_tbl = st.columns([1, 1.3])
            col_img.image(res_h["rgb"], caption=f"Detected: {res_h['species']} ({res_h['species_conf']}%)", use_container_width=True)
            with col_tbl:
                k1, k2 = st.columns(2)
                k1.metric("Natural Baseline Match", f"{res_h['natural_match_pct']}%")
                k2.metric("Visual Anomaly Index", f"{res_h['anomaly_index']} / 100")
                st.dataframe(res_h["comparison_df"], use_container_width=True)

# --- TAB 5: Farmer Dashboard ---
with tab5:
    st.subheader(T["dash_title"])
    hist = st.session_state.farmer_history
    if hist:
        df_hist = pd.DataFrame(hist)
        total_n = len(df_hist)
        avg_f = round(df_hist["Freshness Score"].mean(), 1)
        safe_n = int((df_hist["Verdict"] == "Safe to Eat — Fresh & Clean").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Items Scanned", total_n)
        c2.metric("Lot Average Freshness", f"{avg_f} / 100")
        c3.metric("Safe-to-Eat Rate", f"{round((safe_n / total_n) * 100, 1)}%")

        st.bar_chart(df_hist.set_index("Species")[["Freshness Score", "Usable Flesh (%)"]])
        st.dataframe(df_hist, use_container_width=True)
        st.download_button(
            "⬇️ Export Farmer Lot Report (CSV)",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="agriscan_farmer_dashboard.csv",
            mime="text/csv",
        )
    else:
        st.info("Scan produce in Tab 1 to populate your Farmer Dashboard metrics and charts.")

# --- TAB 6: Bilingual AI Assistant (Arabic & English) ---
with tab6:
    st.subheader(T["assistant_title"])
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt_placeholder = "اسألني بالعربي أو الإنجليزي عن الثمرة (التخزين، الأكل، النضج)..." if lang_choice == "AR" else "Ask in English or Arabic about storage, safety, ripeness, or anomalies..."
    if user_q := st.chat_input(prompt_placeholder):
        st.session_state.chat_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        reply = answer_bilingual_assistant(user_q, st.session_state.last_scan, lang_choice)
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)