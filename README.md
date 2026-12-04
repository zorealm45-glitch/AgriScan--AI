# 🌿 AgriScan AI — ISEF 2027 Edition

**Lightweight Multi-Spectral Computer Vision for Automated Produce Classification, 3-Tier Edibility Diagnostics, and Ripening Anomaly Screening**

## Key Engineering Highlights

* **Ultra-Lightweight Engine (<120 MB RAM):** Pure OpenCV + NumPy + Pillow pipeline engineered for sub-second cloud inference on Streamlit Community Cloud without heavy transformer crashes.
* **Shadow-Proof 3-Tier Edibility Diagnostics:** Uses a 4-pixel eroded interior mask and dual HSV/CIELAB thresholds to separate trimmable bruising (orange) from deep necrotic rot and fungal mold (red).
* **360° Multi-View Fusion:** Evaluates 1–3 angles of the same fruit and fuses worst-case decay with mean usable flesh %.
* **Gray-World Color Constancy & Batch Scanning:** Normalizes ambient lighting shifts and grades multiple produce items in a single basket frame.
* **Natural vs. Forced-Ripening Visual Screening:** Compares two samples using objective morphological and chromatic uniformity metrics, paired with an explicit scientific integrity disclaimer (RGB imaging screens visual/morphological proxies, not direct molecular hormone residues).
* **ISEF Ablation & Benchmark Lab:** Live toggles for Gray-World WB, CLAHE, 4px Erosion, and Apple/Strawberry disambiguation with one-click CSV export for poster charts and confusion matrices.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on GitHub + Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and `README.md` to your GitHub repository.
2. Connect the repo on [Streamlit Community Cloud](https://share.streamlit.io/) and select `app.py` as the main file.
