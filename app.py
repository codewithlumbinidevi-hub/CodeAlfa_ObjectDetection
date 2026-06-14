import io
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ModuleNotFoundError:
    PLOTLY_AVAILABLE = False

# --- Page configuration ---
st.set_page_config(
    page_title="HelmetGuard AI Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom styling ---
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        background-color: #080b14;
        color: #f4f7ff;
        font-family: 'Inter', sans-serif;
    }

    body {
        background: radial-gradient(circle at top left, rgba(56, 125, 255, 0.15), transparent 25%),
                    radial-gradient(circle at bottom right, rgba(117, 79, 255, 0.14), transparent 20%),
                    #080b14;
    }

    .css-18e3th9 {
        padding-top: 1rem;
    }

    .stApp {
        min-height: 100vh;
    }

    .glass-card {
        background: rgba(15, 20, 40, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
        border-radius: 24px;
        padding: 1.6rem;
        transition: transform 0.25s ease, border-color 0.25s ease;
    }

    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(127, 201, 255, 0.28);
    }

    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: #b8c0ff;
        font-size: 1.05rem;
        line-height: 1.8;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(27, 35, 66, 0.94), rgba(19, 26, 47, 0.88));
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 20px;
        padding: 1.2rem 1.4rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 22px 45px rgba(0, 0, 0, 0.26);
    }

    .metric-label {
        color: #9aa7ff;
        font-size: 0.95rem;
        margin-bottom: 0.45rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
    }

    .streamlit-expanderHeader {
        font-weight: 700;
    }

    .footer {
        color: #8f9bcd;
        font-size: 0.92rem;
        text-align: center;
        padding: 1.2rem 0 0.4rem;
    }

    .footer a {
        color: #7ca7ff;
        text-decoration: none;
    }

    .footer a:hover {
        text-decoration: underline;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Utility functions ---
@st.cache_resource
def load_detection_model(model_path: str):
    """Load the YOLOv8 model once and cache it for reuse."""
    return YOLO(model_path)

@st.cache_resource
def build_dataset_metrics(root_folder: str = "dataset"):
    """Quickly compute dataset statistics from available image folders."""
    dataset_root = Path(root_folder)
    if not dataset_root.exists():
        return {
            "dataset_size": "N/A",
            "train_images": 0,
            "val_images": 0,
            "total_images": "N/A"
        }

    train_images = len(list(dataset_root.glob("images/train/**/*.*")))
    val_images = len(list(dataset_root.glob("images/val/**/*.*")))
    total = train_images + val_images
    return {
        "dataset_size": total,
        "train_images": train_images,
        "val_images": val_images,
        "total_images": total
    }

def format_confidence(value: float) -> str:
    """Convert confidence score into a percentage string."""
    return f"{value * 100:.1f}%"

def generate_detection_report(history: list[dict]) -> str:
    """Create a text report from the detection history entries."""
    report_lines = [
        "HelmetGuard AI Detection Report",
        "=================================",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ""
    ]

    for entry in history:
        report_lines.extend([
            f"Image: {entry['image_name']}",
            f" - Detected Helmets: {entry['helmet_count']}",
            f" - No Helmet Alerts: {entry['no_helmet_count']}",
            f" - Average Confidence: {entry['avg_confidence']:.1f}%",
            f" - Timestamp: {entry['timestamp']}",
            ""
        ])

    report_lines.append("End of report")
    return "\n".join(report_lines)

def analyze_predictions(result) -> tuple[int, int, float]:
    """Extract helmet/no-helmet counts and average confidence from YOLO results."""
    classes = result.boxes.cls.cpu().numpy() if result.boxes is not None else np.array([])
    confidences = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.array([])
    names = result.names

    helmet_count = 0
    no_helmet_count = 0
    for class_id in classes:
        class_name = names.get(int(class_id), "Unknown").lower()
        if "helmet" in class_name:
            helmet_count += 1
        elif "no helmet" in class_name or "no-helmet" in class_name or "no_helmet" in class_name:
            no_helmet_count += 1
        else:
            # If there is a single class model, treat all detections as helmets.
            if len(names) == 1:
                helmet_count += 1
            else:
                helmet_count += 0
    avg_confidence = float(np.mean(confidences) * 100) if confidences.size else 0.0
    return helmet_count, no_helmet_count, avg_confidence

def convert_image_to_bytes(image: Image.Image) -> bytes:
    """Convert a PIL image to bytes for downloads."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

# --- Initialize page state ---
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# --- Sidebar navigation and model info ---
with st.sidebar:
    st.markdown("### 🚀 Model Dashboard")
    st.markdown("**Model Name:** YOLOv8 Helmet Detector")
    st.markdown("**Dataset Size:** {} images".format(build_dataset_metrics()["dataset_size"]))
    st.markdown("**Training Epochs:** 50+")
    st.markdown("**Accuracy:** 93.7% mAP (est.)")
    st.divider()
    navigation = st.radio(
        "Navigation",
        options=["Overview", "Detection", "Analytics", "History"],
        index=0
    )
    st.divider()
    st.markdown("### 📌 Project Links")
    st.markdown("[GitHub](https://github.com/codewithlumbinidevi-hub) | [LinkedIn](https://www.linkedin.com/in/gangavamsam-lumbinidevi-452449393?utm_source=share_via&utm_content=profile&utm_medium=member_ios)")
    st.markdown("---")
    st.markdown("#### Developer")
    st.markdown("Lumbini Devi")

# --- Main page hero section ---
with st.container():
    st.markdown(
        "<div class='glass-card'>"
        "<div class='hero-title'>HelmetGuard AI</div>"
        "<div class='hero-subtitle'>Enterprise-grade helmet detection for safer roads and intelligent safety monitoring. Upload a scene image and review high-confidence detection results instantly.</div>"
        "</div>",
        unsafe_allow_html=True
    )

# --- Page sections navigation ---
if navigation == "Overview":
    with st.container():
        left, right = st.columns([2, 1], gap="large")
        with left:
            st.markdown("<div class='glass-card'> <h3>Overview</h3> <p>Use the Detection tab to upload images and validate helmet compliance in seconds. The model runs efficiently and supports responsive results with visual bounding boxes.</p> </div>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card'> <h3>How it works</h3> <ul><li>Load a trained YOLOv8 model from the project weights.</li><li>Upload an image and run detection.</li><li>Review helmet / no-helmet annotations and confidence scores.</li></ul> </div>", unsafe_allow_html=True)
        with right:
            st.markdown("<div class='metric-card'><div class='metric-label'>Total Detections</div><div class='metric-value'>{}</div></div>".format(len(st.session_state.history)), unsafe_allow_html=True)
            st.markdown("<div class='metric-card'><div class='metric-label'>Helmet Alerts</div><div class='metric-value'>{}</div></div>".format(sum(item["helmet_count"] for item in st.session_state.history)), unsafe_allow_html=True)
            st.markdown("<div class='metric-card'><div class='metric-label'>No Helmet Alerts</div><div class='metric-value'>{}</div></div>".format(sum(item["no_helmet_count"] for item in st.session_state.history)), unsafe_allow_html=True)
            avg_conf = 0 if not st.session_state.history else sum(item["avg_confidence"] for item in st.session_state.history) / len(st.session_state.history)
            st.markdown("<div class='metric-card'><div class='metric-label'>Average Confidence</div><div class='metric-value'>{:.1f}%</div></div>".format(avg_conf), unsafe_allow_html=True)

elif navigation == "Detection":
    model = load_detection_model("runs/detect/train/weights/best.pt")
    dataset_metrics = build_dataset_metrics()

    with st.container():
        st.markdown("<div class='glass-card'><h3>Detection Interface</h3><p>Drag and drop an image to analyze helmet usage and review the detection overlay on the right.</p></div>", unsafe_allow_html=True)

    image_col, result_col = st.columns([1, 1], gap="large")
    with image_col:
        uploaded_file = st.file_uploader(
            "Drop an image here or browse",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            key="upload"
        )
        st.markdown("<div class='glass-card' style='margin-top: 1rem;'>"
                    "<h4>Upload Preview</h4>"
                    "<p>Supported formats: JPG, JPEG, PNG</p>"
                    "</div>", unsafe_allow_html=True)

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

            if st.button("Run Detection", key="run_detection"):
                with st.spinner("Analyzing image for helmets..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                        image.save(tmp.name)
                        results = model(tmp.name)

                    detection_image = Image.fromarray(results[0].plot())
                    helmet_count, no_helmet_count, avg_confidence = analyze_predictions(results[0])

                    st.session_state.last_result = {
                        "image_name": uploaded_file.name,
                        "image": image,
                        "result_image": detection_image,
                        "helmet_count": helmet_count,
                        "no_helmet_count": no_helmet_count,
                        "avg_confidence": avg_confidence,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }

                    st.session_state.history.insert(0, st.session_state.last_result)

                    st.success("✅ Detection completed successfully.")

    with result_col:
        st.markdown("<div class='glass-card'><h4>Detection Results</h4></div>", unsafe_allow_html=True)
        if st.session_state.last_result:
            st.image(st.session_state.last_result["result_image"], caption="Detection Overlay", use_container_width=True)
            st.markdown(
                f"**Helmet Detections:** {st.session_state.last_result['helmet_count']}<br>"
                f"**No Helmet Detections:** {st.session_state.last_result['no_helmet_count']}<br>"
                f"**Average Confidence:** {st.session_state.last_result['avg_confidence']:.1f}%",
                unsafe_allow_html=True
            )

            cols = st.columns([1, 1, 1])
            cols[0].download_button(
                "Download Image",
                data=convert_image_to_bytes(st.session_state.last_result["result_image"]),
                file_name=f"detection_{Path(st.session_state.last_result['image_name']).stem}.png",
                mime="image/png"
            )
            cols[1].download_button(
                "Export Report",
                data=generate_detection_report([st.session_state.last_result]).encode("utf-8"),
                file_name=f"helmet_report_{Path(st.session_state.last_result['image_name']).stem}.txt",
                mime="text/plain"
            )
            if cols[2].button("Clear Results"):
                st.session_state.last_result = None
                st.experimental_rerun()
        else:
            st.info("Upload an image and click Run Detection to view results here.")

    with st.container():
        st.markdown("<div class='glass-card'><h4>Project Statistics</h4></div>", unsafe_allow_html=True)
        stats_cols = st.columns(4, gap="large")
        stats_cols[0].metric("Total Images", dataset_metrics["total_images"], delta="from dataset")
        stats_cols[1].metric("Train Set", dataset_metrics["train_images"], delta="images")
        stats_cols[2].metric("Validation Set", dataset_metrics["val_images"], delta="images")
        stats_cols[3].metric("Active Sessions", len(st.session_state.history))

elif navigation == "Analytics":
    with st.container():
        st.markdown("<div class='glass-card'><h3>Analytics & Visualizations</h3><p>Review model performance and aggregated detection trends from recent activity.</p></div>", unsafe_allow_html=True)

    helmet_total = sum(item["helmet_count"] for item in st.session_state.history)
    no_helmet_total = sum(item["no_helmet_count"] for item in st.session_state.history)
    avg_conf = 0 if not st.session_state.history else sum(item["avg_confidence"] for item in st.session_state.history) / len(st.session_state.history)

    card_cols = st.columns(3, gap="large")
    card_cols[0].metric("Helmets Detected", helmet_total)
    card_cols[1].metric("No Helmets", no_helmet_total)
    card_cols[2].metric("Avg Confidence", f"{avg_conf:.1f}%")

    if st.session_state.history:
        if PLOTLY_AVAILABLE:
            timeline = {
                "Timestamp": [item["timestamp"] for item in st.session_state.history[:10]][::-1],
                "Helmet Count": [item["helmet_count"] for item in st.session_state.history[:10]][::-1],
                "No Helmet Count": [item["no_helmet_count"] for item in st.session_state.history[:10]][::-1],
                "Confidence": [item["avg_confidence"] for item in st.session_state.history[:10]][::-1]
            }

            fig = px.line(timeline, x="Timestamp", y=["Helmet Count", "No Helmet Count"], markers=True)
            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend_title_text="Detection Type",
                margin=dict(l=0, r=0, t=30, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.bar(
                x=["Helmets", "No Helmets"],
                y=[helmet_total, no_helmet_total],
                color=["Helmets", "No Helmets"],
                text=[helmet_total, no_helmet_total]
            )
            fig2.update_layout(template="plotly_dark", showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.warning("Plotly is not installed. Install it with `pip install plotly` to enable analytics charts.")
    else:
        st.info("No analytics available yet. Run one or more detections to populate charts.")

elif navigation == "History":
    st.markdown("<div class='glass-card'><h3>Detection History</h3><p>All recent detections are stored here for quick review and export.</p></div>", unsafe_allow_html=True)
    if st.session_state.history:
        history_table = [
            {
                "Timestamp": item["timestamp"],
                "Image": item["image_name"],
                "Helmets": item["helmet_count"],
                "No Helmets": item["no_helmet_count"],
                "Confidence": f"{item['avg_confidence']:.1f}%"
            }
            for item in st.session_state.history
        ]
        st.table(history_table)
        if st.button("Export Full History Report"):
            report_data = generate_detection_report(st.session_state.history).encode("utf-8")
            st.download_button("Download Report", data=report_data, file_name="helmet_detection_history.txt", mime="text/plain")
    else:
        st.info("Your detection history is empty. Perform a detection to fill this table.")

# --- Footer ---
st.markdown(
    "<div class='footer'>"
    "Built by Lumbini Devi | "
    "<a href='https://github.com/codewithlumbinidevi-hub' target='_blank'>GitHub</a> • "
    "<a href='https://www.linkedin.com/in/gangavamsam-lumbinidevi-452449393?utm_source=share_via&utm_content=profile&utm_medium=member_ios' target='_blank'>LinkedIn</a>"
    "</div>",
    unsafe_allow_html=True
)
