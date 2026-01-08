import streamlit as st
import onnxruntime as ort
import numpy as np
import cv2
from PIL import Image
import time

# Konfigurasi halaman
st.set_page_config(
    page_title="Malaria Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Styles
st.markdown("""
<style>
/* Reset dan base styling */
* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

/* Area utama aplikasi */
.main {
    padding: 2rem;
    background-color: #ffffff;
    max-width: 100%;
    margin: 0 auto;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
}

/* Responsive container */
@media (max-width: 1200px) {
    .main {
        padding: 1.5rem;
    }
}

@media (max-width: 768px) {
    .main {
        padding: 1rem;
    }
}

/* Layout utama */
.block-container {
    max-width: 100%;
    padding: 0;
}

.stApp {
    max-width: 100%;
    overflow-x: hidden;
}

/* Kolom */
.row-widget.stHorizontal {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin: 0 -0.5rem;
}

.stColumn {
    flex: 1;
    min-width: 300px;
    padding: 0.5rem;
}

@media (max-width: 768px) {
    .stColumn {
        min-width: 100%;
        padding: 0.25rem;
    }
}

/* Hasil prediksi */
.result-container {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 2rem;
}

.result-box {
    flex: 1;
    min-width: 300px;
    background: #ffffff;
    padding: 1.5rem;
    border-radius: 15px;
    margin: 0;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    border: 1px solid rgba(0, 0, 0, 0.1);
    transition: all 0.3s ease;
}

@media (max-width: 768px) {
    .result-box {
        min-width: 100%;
        padding: 1rem;
    }
}

/* Detail prediksi */
.prediction-details {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    width: 100%;
    margin-top: 1rem;
}

.prediction-item {
    display: flex;
    flex-direction: row;
    gap: 0.5rem;
    padding: 0.25rem 0;
    width: 100%;
    align-items: center;
}

.prediction-label {
    font-weight: bold;
    color: #000000;
    min-width: 120px;
}

.prediction-value {
    color: #000000;
}

/* Gambar */
.stImage {
    max-width: 10%;
    height: auto;
    object-fit: contain;
}

.image-container {
    width: 10%;
    display: flex;
    justify-content: center;
    align-items: center;
    margin-bottom: 1rem;
}

/* Sidebar */
.sidebar .sidebar-content {
    background: #2c3e50;
    color: white;
    min-height: 100vh;
    position: sticky;
    top: 0;
}

@media (max-width: 768px) {
    .sidebar .sidebar-content {
        position: relative;
        min-height: auto;
    }
}

/* Header */
.header-container {
    text-align: center;
    margin-bottom: 2rem;
    padding: 1rem;
}

.upload-header {
    font-size: 1.8rem;
    color: #000000;
    margin-bottom: 1.5rem;
    text-align: center;
    font-weight: bold;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
}

@media (max-width: 768px) {
    .upload-header {
        font-size: 1.5rem;
    }
}

/* Performan model */
.performance-container {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin-top: 2rem;
}

.performance-box {
    flex: 1;
    min-width: 300px;
    text-align: center;
    padding: 1rem;
    background: #ffffff;
    border-radius: 15px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

@media (max-width: 768px) {
    .performance-box {
        min-width: 100%;
    }
}

/* File uploader */
.stFileUploader {
    border-radius: 10px;
    padding: 1rem;
    background: #ffffff;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    margin-bottom: 1rem;
}

/* Nama file dan ukuran */
.stFileUploader .stMarkdown p {
    color: #000000 !important;
}

.stFileUploader .stMarkdown small {
    color: #000000 !important;
}

.stFileUploader .stMarkdown {
    color: #000000 !important;
}

.stFileUploader .stMarkdown * {
    color: #000000 !important;
}

.stFileUploader .stMarkdown {
    display: none;
}

/* Indikator hasil */
.normal-result {
    background-color: #e8f5e9;
    border-left: 5px solid #4CAF50;
}

.malaria-result {
    background-color: #ffebee;
    border-left: 5px solid #f44336;
}

.result-label {
    padding: 0.5rem 1rem;
    border-radius: 5px;
    font-weight: bold;
}

.normal-label {
    background-color: #4CAF50;
    color: white;
}

.malaria-label {
    background-color: #f44336;
    color: white;
}

.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown p {
    color: #000000;
}

.prediction-label, .prediction-value {
    font-size: 1rem;
}

.performance-title, .performance-item {
    font-size: 1.1rem;
    margin: 0.5rem 0;
}

.sidebar .stMarkdown p,
.sidebar .stMarkdown h1,
.sidebar .stMarkdown h2,
.sidebar .stMarkdown h3 {
    color: white !important;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    border: none;
    padding: 0.5rem 1rem;
    border-radius: 5px;
    font-weight: bold;
    transition: all 0.3s ease;
}

.stSpinner {
    color: #4CAF50;
}

.stButton>button:hover {
    background-color: #45a049;
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
}
</style>
""", unsafe_allow_html=True)

# Konfigurasi model ONNX
MODEL_PATHS = {
    "EfficientNet-B0": "efficientnet_b0.onnx",
    "ResNet-34": "resnet_34.onnx",
    "MobileNetV2": "mobilenet_v2.onnx"
}

# Mean dan Std sesuai dengan training
mean = np.array([0.7777, 0.7363, 0.6791], dtype=np.float32)
std = np.array([0.1700, 0.1890, 0.2412], dtype=np.float32)

# Fungsi untuk preprocessing gambar
def preprocess_image(image):
    image = np.array(image)
    image = cv2.resize(image, (224, 224))
    if image.shape[-1] != 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = (image - mean) / std
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)
    return image

# Fungsi untuk melakukan prediksi
def predict(image, session):
    image = preprocess_image(image)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    outputs = session.run([output_name], {input_name: image})
    predictions = outputs[0][0]
    exp_preds = np.exp(predictions - np.max(predictions))
    probabilities = exp_preds / np.sum(exp_preds)
    predicted_class = np.argmax(probabilities)
    confidence_score = probabilities[predicted_class]
    return predicted_class, confidence_score

# Dictionary untuk teks dalam bahasa Inggris
TEXTS = {
    "title": "Malaria Detection System",
    "subtitle": "Blood Cell Analysis Using Multiple Deep Learning Models",
    "about_app": "About the Application",
    "app_description": "This application uses three deep learning models to detect malaria:",
    "how_to_use": "How to Use",
    "instructions": [
        "Upload blood cell image",
        "Wait for prediction process",
        "View results from all three models",
        "Compare inference time"
    ],
    "upload_header": "Upload Blood Cell Image",
    "loading_models": "Loading models... Please wait",
    "image_caption": "Blood Cell Image",
    "prediction_results": "Prediction Results",
    "class": "Class",
    "confidence": "Confidence",
    "time"      : "Time",
    "seconds": "seconds",
    "performance_summary": "Model Performance Summary",
    "total_time": "Total Time",
    "average": "Average",
    "seconds_per_image": "seconds/image"
}

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <h1 style='color: #000000;'>{}</h1>
    </div>
    """.format(TEXTS["about_app"]), unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: rgba(255, 255, 255, 0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;'>
        {}<br>
        - EfficientNet-B0<br>
        - ResNet-34<br>
        - MobileNetV2
    </div>
    """.format(TEXTS["app_description"]), unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### {}".format(TEXTS["how_to_use"]))
    st.markdown("""
    <div style='background: rgba(255, 255, 255, 0.1); padding: 1rem; border-radius: 10px;'>
        1. {}<br>
        2. {}<br>
        3. {}<br>
        4. {}
    </div>
    """.format(*TEXTS["instructions"]), unsafe_allow_html=True)

# Header utama
st.markdown("""
<div class='header-container'>
    <h1 style='color: #000000;'>🔬 {} 🔬</h1>
    <h2 style='color: #000000;'>{} </h2>
</div>
""".format(TEXTS["title"], TEXTS["subtitle"]), unsafe_allow_html=True)

# Upload section
st.markdown('<p class="upload-header">{}</p>'.format(TEXTS["upload_header"]), unsafe_allow_html=True)
uploaded_files = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"], accept_multiple_files=True, label_visibility="collapsed")

if uploaded_files:
    # Load ketiga model
    with st.spinner(TEXTS["loading_models"]):
        session_effnet = ort.InferenceSession(MODEL_PATHS["EfficientNet-B0"])
        session_resnet = ort.InferenceSession(MODEL_PATHS["ResNet-34"])
        session_mobilenet = ort.InferenceSession(MODEL_PATHS["MobileNetV2"])
    
    # Mapping class
    class_names = ["Malaria", "Normal"]
    
    # List untuk menyimpan waktu inferensi
    inference_times = {"EfficientNet-B0": [], "ResNet-34": [], "MobileNetV2": []}
    
    # Loop untuk setiap gambar
    for i, uploaded_file in enumerate(uploaded_files):
        image = Image.open(uploaded_file)
        
        # Tampilkan gambar dengan caption yang lebih menarik
        st.markdown(f"### Analysis of Image {i+1}")
        col_img, col_info = st.columns([1, 3])
        
        with col_img:
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(image, caption=TEXTS["image_caption"], use_column_width=False, width=350)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_info:
            st.markdown('<div class="result-container">', unsafe_allow_html=True)
            st.markdown("#### {}".format(TEXTS["prediction_results"]))
            
            # Buat tiga kolom untuk hasil
            col1, col2, col3 = st.columns(3)
            
            # Inferensi EfficientNet-B0
            with col1:
                st.markdown("**EfficientNet-B0**")
                start_time = time.time()
                pred, conf = predict(image, session_effnet)
                end_time = time.time()
                inference_times["EfficientNet-B0"].append(end_time - start_time)
                result_class = "normal" if class_names[pred] == "Normal" else "malaria"
                st.markdown(f"""
                <div class='result-box {result_class}-result'>
                    <div class='result-label {result_class}-label'>
                        {TEXTS["class"]}: {class_names[pred]}
                    </div>
                    <div class='prediction-details'>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["confidence"]}:</div>
                            <div class='prediction-value'>{conf:.4f}</div>
                        </div>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["time"]}:</div>
                            <div class='prediction-value'>{end_time - start_time:.4f} {TEXTS["seconds"]}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Inferensi ResNet-34
            with col2:
                st.markdown("**ResNet-34**")
                start_time = time.time()
                pred, conf = predict(image, session_resnet)
                end_time = time.time()
                inference_times["ResNet-34"].append(end_time - start_time)
                result_class = "normal" if class_names[pred] == "Normal" else "malaria"
                st.markdown(f"""
                <div class='result-box {result_class}-result'>
                    <div class='result-label {result_class}-label'>
                        {TEXTS["class"]}: {class_names[pred]}
                    </div>
                    <div class='prediction-details'>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["confidence"]}:</div>
                            <div class='prediction-value'>{conf:.4f}</div>
                        </div>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["time"]}:</div>
                            <div class='prediction-value'>{end_time - start_time:.4f} {TEXTS["seconds"]}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Inferensi MobileNetV2
            with col3:
                st.markdown("**MobileNetV2**")
                start_time = time.time()
                pred, conf = predict(image, session_mobilenet)
                end_time = time.time()
                inference_times["MobileNetV2"].append(end_time - start_time)
                result_class = "normal" if class_names[pred] == "Normal" else "malaria"
                st.markdown(f"""
                <div class='result-box {result_class}-result'>
                    <div class='result-label {result_class}-label'>
                        {TEXTS["class"]}: {class_names[pred]}
                    </div>
                    <div class='prediction-details'>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["confidence"]}:</div>
                            <div class='prediction-value'>{conf:.4f}</div>
                        </div>
                        <div class='prediction-item'>
                            <div class='prediction-label'>{TEXTS["time"]}:</div>
                            <div class='prediction-value'>{end_time - start_time:.4f} {TEXTS["seconds"]}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
    
    # Ringkasan Waktu Inferensi dengan visualisasi
    st.markdown("### 📊 {}".format(TEXTS["performance_summary"]))
    col1, col2, col3 = st.columns(3)
    
    for model, times in inference_times.items():
        total_time = np.sum(times)
        avg_time = np.mean(times)
        
        with (col1 if model == "EfficientNet-B0" else col2 if model == "ResNet-34" else col3):
            st.markdown(f"""
            <div class='result-box performance-box'>
                <div class='performance-title'>{model}</div>
                <div class='performance-item'>
                    {TEXTS["total_time"]}: {total_time:.4f} {TEXTS["seconds"]}
                </div>
                <div class='performance-item'>
                    {TEXTS["average"]}: {avg_time:.4f} {TEXTS["seconds_per_image"]}
                </div>
            </div>
            """, unsafe_allow_html=True)

