import streamlit as st
import cv2
import numpy as np
import torch
import imagehash
import pymongo
from PIL import Image
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


from pymongo import MongoClient
from datetime import datetime
import tempfile
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

# Load models
# Make sure these paths are correct for your environment
yolo_model = YOLO("best.pt")
mobilenet_model = load_model("mobilenet_best_model.h5", compile=False)


# MongoDB Setup
client = MongoClient("mongodb://localhost:27017/")
db = client["car_damage_db"]
collection = db["image_hashes"]

severity_labels = ["Minor", "Moderate", "Severe"]
damage_labels = {
    0: "Damaged Door", 1: "Damaged Window", 2: "Damaged Headlight", 3: "Damaged Mirror",
    4: "Dent", 5: "Damaged Hood", 6: "Damaged Bumper", 7: "Damaged Windshield"
}
cost_mapping = {
    "Damaged Door": {"Minor": 2000, "Moderate": 4000, "Severe": 6000},
    "Damaged Window": {"Minor": 1000, "Moderate": 3000, "Severe": 5000},
    "Damaged Headlight": {"Minor": 1500, "Moderate": 3500, "Severe": 5500},
    "Damaged Mirror": {"Minor": 800, "Moderate": 2000, "Severe": 3000},
    "Dent": {"Minor": 1200, "Moderate": 2800, "Severe": 4500},
    "Damaged Hood": {"Minor": 1800, "Moderate": 3700, "Severe": 5800},
    "Damaged Bumper": {"Minor": 1600, "Moderate": 3400, "Severe": 5200},
    "Damaged Windshield": {"Minor": 1400, "Moderate": 3200, "Severe": 4900},
}

pdfmetrics.registerFont(TTFont('Times-Roman', 'times.ttf'))

def compute_phash_cv2(cv2_image):
    image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image).convert("L").resize((32, 32))
    return str(imagehash.phash(pil_image))

def is_duplicate_frame(cv2_image):
    new_hash = compute_phash_cv2(cv2_image)
    existing = collection.find_one({"hash": new_hash})
    if existing:
        return True
    else:
        collection.insert_one({"hash": new_hash, "timestamp": datetime.now()}) # Added timestamp for better record-keeping
        return False

def detect_damage_type(image):
    results = yolo_model(image)
    boxes = results[0].boxes
    damage_info = []
    for box in boxes:
        cls_id = int(box.cls[0])
        label = damage_labels.get(cls_id, "Unknown")
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        damage_info.append((label, xyxy))
    return results[0].plot(), damage_info

def predict_severity(image):
    # Ensure image is in RGB for MobileNet, even if loaded as BGR by OpenCV
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image # Assume it's already RGB or grayscale to be handled by resize
        
    image_resized = cv2.resize(image_rgb, (224, 224)) / 255.0
    image_expanded = np.expand_dims(image_resized, axis=0)
    prediction = mobilenet_model.predict(image_expanded)
    severity_index = np.argmax(prediction)
    return severity_labels[severity_index]

def draw_result(image, damage_info, original_frame, name):
    font = cv2.FONT_HERSHEY_SIMPLEX
    x_left, y_bottom = 10, image.shape[0] - 100
    x_right, y_cost = image.shape[1] - 300, image.shape[0] - 100

    displayed_types = []
    total_cost = 0

    for damage_type, xyxy in damage_info:
        x1, y1, x2, y2 = xyxy
        cropped = original_frame[y1:y2, x1:x2] # Use original_frame for cropping
        if cropped.size == 0 or cropped.shape[0] == 0 or cropped.shape[1] == 0:
            continue
        severity = predict_severity(cropped)
        cost = cost_mapping.get(damage_type, {}).get(severity, 0)
        displayed_types.append((damage_type, severity, cost))
        total_cost += cost

    # Draw on the annotated image for display
    for i, (dtype, severity, cost) in enumerate(displayed_types):
        cv2.putText(image, f"{dtype} | Severity: {severity}", (x_left, y_bottom + i * 25), font, 0.8, (0, 0, 255), 2)
        cv2.putText(image, f"Cost: Rs.{cost}", (x_right, y_cost + i * 25), font, 0.8, (0, 128, 0), 2)

    cv2.putText(image, f"Total Repair Cost: Rs.{total_cost}", (x_right, y_cost + (len(displayed_types)+1) * 25), font, 0.8, (255, 0, 0), 2)

    # Generate PDF report
    report_path = generate_pdf_report(name, displayed_types, total_cost, image) # Pass the annotated image for the report image
    return image, report_path, displayed_types, total_cost

def generate_pdf_report(name, displayed_types, total_cost, frame_for_report):
    now = datetime.now()
    timestamp = now.strftime('%Y%m%d_%H%M%S')
    
    output_dir = os.path.join(os.getcwd(), "reports")
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"damage_report_{name.replace(' ', '_')}_{timestamp}.pdf"
    image_filename = f"frame_{name.replace(' ', '_')}_{timestamp}.jpg"
    
    full_image_path = os.path.join(output_dir, image_filename)
    full_pdf_path = os.path.join(output_dir, filename)
    
    cv2.imwrite(full_image_path, frame_for_report) # Save the annotated frame for the report
    
    doc = SimpleDocTemplate(full_pdf_path, pagesize=A4)
    elements = []

    heading_style = ParagraphStyle(name="Heading", fontName="Times-Roman", fontSize=22, leading=26)
    subheading_style = ParagraphStyle(name="SubHeading", fontName="Times-Roman", fontSize=16, leading=20)
    table_font_size = 16

    elements.append(Paragraph("Vehicle Damage And Cost Estimation Report", heading_style))
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(f"Name: {name}", subheading_style))
    elements.append(Paragraph(f"Date: {now.strftime('%Y-%m-%d')}", subheading_style))
    elements.append(Paragraph(f"Time: {now.strftime('%H:%M:%S')}", subheading_style))
    elements.append(Spacer(1, 20))

    rl_image = RLImage(full_image_path, width=400, height=225)
    elements.append(rl_image)
    elements.append(Spacer(1, 20))

    data = [["Type of Damage", "Severity", "Cost (INR)"]]
    for dtype, severity, cost in displayed_types:
        data.append([dtype, severity, f"Rs. {cost}"])
    data.append(["", "Total", f"Rs. {total_cost}"])

    table = Table(data, colWidths=[200, 150, 150])
    table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Times-Roman'),
        ('FONTSIZE', (0, 0), (-1, -1), table_font_size),
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('BACKGROUND', (0, 1), (-1, -2), colors.beige),
        ('BACKGROUND', (0, -1), (-1, -1), colors.lightgrey),
    ]))

    elements.append(table)
    doc.build(elements)
    return full_pdf_path

def process_video(video_path, name):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Error: Could not open video file.")
        return None, None, None, 0
    
    # Read the first frame as the 'original' for display
    ret, original_frame = cap.read()
    if not ret:
        cap.release()
        st.error("Error: Could not read first frame of video.")
        return None, None, None, 0

    # Initialize variables for the best result
    best_result_frame = None
    best_pdf_path = None
    best_displayed_types = []
    best_total_cost = 0

    frame_count = 0
    # Use st.progress for video processing feedback
    progress_bar = st.progress(0, text="Processing video frames...")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        ret, frame = cap.read()
        if not ret:
            progress_bar.progress(1.0, text="Video processing complete.")
            break
        
        # Update progress bar
        progress_bar.progress(frame_count / total_frames, text=f"Processing frame {frame_count}/{total_frames}...")

        # Process every Nth frame to avoid excessive computation
        # Adjust this value based on video length and desired responsiveness
        if frame_count % 10 == 0: 
            if not is_duplicate_frame(frame):
                annotated_frame, damage_info = detect_damage_type(frame)
                if damage_info:
                    # Draw results on a copy of the annotated frame for PDF image
                    frame_for_pdf_image = annotated_frame.copy() 
                    
                    # Store the results if current frame has more significant damage or is the first detection
                    current_result_frame, current_pdf_path, current_displayed_types, current_frame_cost = draw_result(frame_for_pdf_image, damage_info, frame, name)
                    
                    if current_frame_cost > best_total_cost: # Keep the frame with the highest cost/damage
                        best_result_frame = current_result_frame
                        best_pdf_path = current_pdf_path
                        best_displayed_types = current_displayed_types
                        best_total_cost = current_frame_cost
        frame_count += 1
    
    cap.release()
    
    # Return the first frame as 'original' for display, and the best detected frame's analysis
    return original_frame, best_result_frame, best_pdf_path, best_displayed_types, best_total_cost

def display_results_section(original_frame, result_frame, displayed_types, total_cost, pdf_path, name):
    """Display results in a consistent format for all input methods"""
    st.markdown("---")
    st.markdown("### 🔍 Detection Results")
    
    # Two-column layout for before/after
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Original")
        st.image(original_frame, channels="BGR", use_container_width=True)
    with col2:
        st.markdown("#### Damage Analysis")
        st.image(result_frame, channels="BGR", use_container_width=True)

    # Damage report in an expandable section
    with st.expander("📋 Detailed Damage Report", expanded=True):
        st.markdown(
            f"""
            <div class="report-container">
                <h3 style="margin-bottom: 20px; color: white;">🧾 Damage Assessment Summary</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        if displayed_types:
            for dtype, severity, cost in displayed_types:
                severity_color = "#FF5722" if severity.lower() == "severe" else "#FFC107" if severity.lower() == "moderate" else "#4CAF50"
                st.markdown(
                    f"""
                    <div class="damage-card">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <h4 style="margin: 0; color: white;">{dtype}</h4>
                                <p style="margin: 5px 0 0 0; color: #B0BEC5;">Damage detected</p>
                            </div>
                            <div style="text-align: right;">
                                <span style="background-color: {severity_color}; 
                                            padding: 3px 10px; 
                                            border-radius: 15px; 
                                            color: white;
                                            font-size: 0.8em;">
                                    {severity}
                                </span>
                                <p style="margin: 5px 0 0 0; font-size: 1.2em; color: white;">₹{cost}</p>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown(
                f"""
                <div class="total-cost">
                    <p style="margin: 0; color: white;">Total Estimated Repair Cost</p>
                    <p style="margin: 0; font-size: 1.5em; color: white;">₹{total_cost}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("No specific damages were identified for detailed reporting.")


    # --- Interactive Charts Section ---
    if displayed_types:
        st.markdown("---")
        st.markdown("### 📊 Damage Analysis Insights")
        
        tab1, tab2, tab3 = st.tabs(["Damage Frequency", "Cost Distribution", "Severity Breakdown"])
        
        with tab1:
            damage_counts = {}
            for dtype, severity, cost in displayed_types:
                damage_counts[dtype] = damage_counts.get(dtype, 0) + 1
            
            if damage_counts:
                fig1 = px.bar(
                    x=list(damage_counts.keys()),
                    y=list(damage_counts.values()),
                    color=list(damage_counts.keys()),
                    labels={'x': 'Damage Type', 'y': 'Count'},
                    title="Frequency of Damage Types"
                )
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.info("No data for damage frequency.")
        
        with tab2:
            cost_distribution = {}
            for dtype, severity, cost in displayed_types:
                cost_distribution[dtype] = cost_distribution.get(dtype, 0) + cost
            
            if cost_distribution:
                fig2 = px.pie(
                    names=list(cost_distribution.keys()),
                    values=list(cost_distribution.values()),
                    title="Cost Distribution by Damage Type",
                    hole=0.3
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No data for cost distribution.")
        
        with tab3:
            severity_counts = {}
            for dtype, severity, cost in displayed_types:
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            if severity_counts:
                fig3 = px.bar(
                    x=list(severity_counts.keys()),
                    y=list(severity_counts.values()),
                    color=list(severity_counts.keys()),
                    color_discrete_sequence=['#FF5722', '#FFC107', '#4CAF50'],
                    labels={'x': 'Severity Level', 'y': 'Count'},
                    title="Severity Level Distribution"
                )
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("No data for severity breakdown.")

    # PDF download section
    st.markdown("---")
    st.markdown("### 📄 Report Generation")
    
    # Check if a PDF path exists in session state before showing the button
    if pdf_path and os.path.exists(pdf_path):
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            with open(pdf_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Comprehensive Report (PDF)",
                    f,
                    file_name=f"Vehicle_Damage_Report_{name.replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    help="Click to download a detailed PDF report with all findings",
                    key="download_button"  # Unique key to prevent rerun
                )
                st.success("✅ Report generated successfully!")
                
    else:
        # Only show this info if no PDF path is available
        st.info("No report available for download yet. Please analyze an image or video first.")


# --- Streamlit App UI ---
st.set_page_config(
    page_title="Vehicle Damage Detection",
    layout="centered",
    page_icon="🚗"
)

# Custom CSS for background and styling
st.markdown(
    """
    <style>
    /* Overall app background - ensure it's not transparent to show the image */
    .main {
        background-image: url("https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?ixlib=rb-1.2.1&auto=format&fit=crop&w=1480&q=80");
        background-size: cover;
        background-attachment: fixed;
    }
    /* Main content area background for Streamlit app */
    .stApp {
        background-color: rgba(255, 255, 255, 0.9); /* Your existing translucent background */
    }
    .report-container {
        background: linear-gradient(145deg, #1e3c72, #2a5298);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
        margin-bottom: 25px;
    }
    .damage-card {
        background: rgba(46, 59, 78, 0.8);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 5px solid #4CAF50;
        transition: all 0.3s ease;
    }
    .damage-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    .total-cost {
        background: linear-gradient(to right, #1B5E20, #2E7D32);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2em;
        margin-top: 20px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .section-title {
        color: #2a5298;
        border-bottom: 2px solid #2a5298;
        padding-bottom: 5px;
        margin-bottom: 15px;
    }
    .stButton>button {
        background: linear-gradient(to right, #1e3c72, #2a5298);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 20px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }

    /* --- IMPORTANT: Fix for text visibility --- */

    /* Universal text color for almost all standard Streamlit text elements */
    body, /* Catch-all for basic page text */
    p,    /* Standard paragraphs */
    span, /* Generic text spans */
    label, /* All labels for widgets */
    .stMarkdownContainer p, /* Text inside markdown containers */
    .stMarkdownContainer span, /* Text inside markdown containers */
    div[data-testid^="stBlock"] p, /* Text in general blocks */
    div[data-testid^="stBlock"] span, /* Text in general blocks */
    div[data-testid^="stText"] { /* Generic text component */
        color: #333333 !important; /* A very dark gray for general text */
    }

    /* Explicitly target text inside applicant information and input method headers */
    div[data-testid="stVerticalBlock"] > div > div > h3,
    div[data-testid="stVerticalBlock"] > div > div > p,
    div[data-testid="stVerticalBlock"] > div > div > span,
    div[data-testid="stHorizontalBlock"] > div > div > p,
    div[data-testid="stHorizontalBlock"] > div > div > span {
        color: #333333 !important;
    }

    /* Input text field color */
    .stTextInput input {
        color: #333333 !important; /* Dark gray for text inside the input field */
        background-color: #f0f2f6; /* Slightly off-white background for input for better contrast */
        border: 1px solid #ced4da; /* Subtle border */
        border-radius: 5px;
        padding: 8px 12px;
    }
    .stTextInput input::placeholder { /* Placeholder text color */
        color: #666666 !important;
    }

    /* Streamlit's Alert Boxes (Info, Warning, Success, Error) */
    div[data-testid="stAlert"] { /* General selector for any alert box */
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
        font-size: 1rem;
        line-height: 1.5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    /* Specific styles for INFO alerts (e.g., "Please enter your name...") */
    .stAlert.st-info {
        background-color: #e0f7fa !important; /* A light, but more saturated blue background */
        border-color: #b2ebf2 !important; /* Matching border */
        color: #000000 !important; /* Pure black text */
    }
    /* Ensure all direct text content within an info alert is black, and target common Streamlit internal text classes */
    .stAlert.st-info p,
    .stAlert.st-info span,
    .stAlert.st-info .stMarkdownContainer p,
    .stAlert.st-info .stMarkdownContainer span,
    .stAlert.st-info div[data-testid^="stText"], /* Catch any stText inside */
    .st-emotion-cache-nahz7x p /* Specific for info text in screenshot 2238a7.png and image_f0566b.png */
    {
        color: #000000 !important; /* Ensure black text for info box contents */
    }
    
    /* Specific styles for WARNING alerts (e.g., if you use st.warning) */
    .stAlert.st-warning {
        background-color: #fff8e1 !important; /* Light orange/yellow background */
        border-color: #ffe082 !important; /* Matching border */
        color: #000000 !important; /* Pure black text */
    }
    .stAlert.st-warning p,
    .stAlert.st-warning span,
    .stAlert.st-warning .stMarkdownContainer p,
    .stAlert.st-warning .stMarkdownContainer span,
    .stAlert.st-warning div[data-testid^="stText"] {
        color: #000000 !important; /* Ensure black text for warning box contents */
    }
    
    /* Ensure other alerts are also clearly visible */
    .stAlert.st-success {
        background-color: #e8f5e9 !important; /* Light green */
        border-color: #c8e6c9 !important;
        color: #000000 !important;
    }
    .stAlert.st-error {
        background-color: #fbe9e7 !important; /* Light red */
        border-color: #ffccbc !important;
        color: #000000 !important;
    }
    .stAlert.st-success p, .stAlert.st-error p, .stAlert.st-success span, .stAlert.st-error span {
        color: #000000 !important; /* Black text for success/error alerts */
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #2a5298 !important; /* Darker blue for headings */
    }

    /* Radio button text specifically */
    /* Target the text content inside the radio button labels using their dynamic classes and common structures */
    div[data-testid="stRadio"] label[data-testid^="stWidgetLabel"] p,
    div[data-testid="stRadio"] label[data-testid^="stWidgetLabel"] span,
    .st-emotion-cache-1g85p1p span, /* Common class for radio button label text */
    .st-emotion-cache-1g85p1p p, /* Common class for radio button label text */
    .st-emotion-cache-nahz7x p /* Based on inspection of similar Streamlit elements, seen in image_2238a7.png */
    {
        color: #333333 !important; /* Dark gray for radio button labels */
    }
    /* Ensure the radio button 'dots' are visible */
    .stRadio input[type="radio"]:checked + div > div { /* The filled dot when selected */
        background-color: #2a5298 !important; /* Dark blue for active dot */
        border-color: #2a5298 !important;
    }
    .stRadio input[type="radio"] + div > div { /* The outline of the dot when not selected */
        border-color: #666666 !important; /* Darker gray for inactive dot border */
    }

    /* File Uploader specific styling */
    div[data-testid="stFileUploaderDropzone"] {
        background-color: #2d2d2d !important; /* Dark background for the dropzone itself */
        border: 2px dashed #666666 !important; /* Visible dashed border */
        border-radius: 10px;
        color: #ffffff !important; /* Default text color for direct children */
        text-align: center;
        padding: 20px;
    }
    /* Explicitly target text inside the dropzone using their common emotion cache classes */
    .st-emotion-cache-1v0bbb.e1b8m9k60, /* Common class for "Drag and drop file here" text */
    .st-emotion-cache-s2s1z6.e1b8m9k60, /* Common class for "Limit 200MB..." text */
    div[data-testid="stFileUploaderDropzone"] p, /* fallback */
    div[data-testid="stFileUploaderDropzone"] span, /* fallback */
    .st-emotion-cache-nahz7x p, /* Another generic text class that might appear there */
    .st-emotion-cache-vd9m5p.e16z5j9u0 span /* This class is often used for the 'Drag and drop' text. */
    {
        color: #ffffff !important; /* Ensure text inside dropzone is white */
    }

    /* "Browse files" button inside uploader */
    div[data-testid="stFileUploaderUploadButton"] button {
        background-color: #2a5298 !important; /* Dark blue button */
        color: white !important; /* White text */
        border: none !important;
        border-radius: 5px !important;
        padding: 8px 15px !important;
        font-weight: bold !important;
    }
    /* Ensure the uploaded file name is also visible */
    .st-emotion-cache-13ln4z p, /* Common class for file name text */
    .st-emotion-cache-13ln4z span /* Common class for file name text */
    {
        color: #333333 !important; /* Dark gray for uploaded file name */
    }

    /* Styling for "Damage Assessment Summary" and "Damage detected" text */
    /* Target h3 inside report-container */
    .report-container h3 {
        color: white !important; /* Ensure the summary heading is white */
    }
    /* Target damage card text */
    .damage-card h4 {
        color: white !important; /* "Damaged Headlight", "Damaged Hood" etc. */
    }
    .damage-card p {
        color: #B0BEC5 !important; /* "Damage detected" */
    }
    /* Target total cost text */
    .total-cost p {
        color: white !important; /* "Total Estimated Repair Cost" */
    }
    /* Ensure the currency symbol and value are also white */
    .total-cost p:last-child { /* Targets the p tag with the actual cost */
        color: white !important;
    }

    /* Tooltip text color for download button */
    .st-emotion-cache-fyb0j7 /* Common Streamlit tooltip class for help text */
    .tooltip-content { /* A custom class or targeting the span/p within the tooltip */
        color: #000000 !important; /* Black text for tooltips */
        background-color: #f0f2f6 !important; /* Light background for tooltip */
        border: 1px solid #ced4da !important;
    }
    /* More direct target for tooltip text */
    .st-emotion-cache-17l02k p, /* Specific p tag inside tooltip in some Streamlit versions */
    .st-emotion-cache-17l02k span /* Specific span tag inside tooltip in some Streamlit versions */
    {
        color: #000000 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Main title with icon and gradient text
st.markdown(
    """
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: #2a5298; 
                   font-size: 2.5em; 
                   text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
                   background: linear-gradient(45deg, #1e3c72, #2a5298);
                   -webkit-background-clip: text;
                   -webkit-text-fill-color: transparent;
                   display: inline;">
            🚗 Vehicle Damage Detection
        </h1>
        <p style="color: #555; font-size: 1.1em; margin-top: -10px;">
            AI-powered damage assessment and automated report generation
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Initialize session state variables
if 'displayed_types' not in st.session_state:
    st.session_state.displayed_types = []
if 'total_cost' not in st.session_state:
    st.session_state.total_cost = 0
if 'pdf_path' not in st.session_state:
    st.session_state.pdf_path = None
if 'original_frame_display' not in st.session_state:
    st.session_state.original_frame_display = None
if 'result_frame_display' not in st.session_state:
    st.session_state.result_frame_display = None
if 'applicant_name' not in st.session_state:
    st.session_state.applicant_name = ""
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False


# --- User Input Section ---
with st.container():
    st.markdown("### 📝 Applicant Information")
    name_input = st.text_input("Enter your full name", placeholder="John Doe", key="applicant_name_input")
    st.session_state.applicant_name = name_input # Update session state with the name

    # Input mode selection with icons
    st.markdown("### 📷 Input Method")
    mode = st.radio(
        "Choose how to provide vehicle images:",
        ["Upload Image/Video", "Use Webcam"],
        horizontal=True,
        label_visibility="collapsed"
    )

if st.session_state.applicant_name:
    if mode == "Upload Image/Video":
        st.markdown("### 📤 Upload Media")
        uploaded_file = st.file_uploader(
            "Drag and drop or click to browse files (JPG, PNG, MP4)",
            type=["jpg", "jpeg", "png", "mp4"],
            label_visibility="collapsed",
            key="file_uploader" # Added key for uniqueness
        )
        
        if uploaded_file and not st.session_state.processing_complete:
            # Clear previous results if a new file is uploaded
            if 'last_uploaded_file_id' not in st.session_state or st.session_state.last_uploaded_file_id != uploaded_file.file_id:
                st.session_state.displayed_types = []
                st.session_state.total_cost = 0
                st.session_state.pdf_path = None
                st.session_state.original_frame_display = None
                st.session_state.result_frame_display = None
                st.session_state.last_uploaded_file_id = uploaded_file.file_id
                st.session_state.processing_complete = False

            with st.spinner("🔍 Analyzing your vehicle for damage..."):
                with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name

                if uploaded_file.type.startswith("image"):
                    image = cv2.imread(tmp_path)
                    # Check for duplicate after loading
                    if image is None: # Handle cases where image might not load
                        st.error("❌ Could not load image. Please ensure it's a valid image file.")
                    elif is_duplicate_frame(image):
                        st.error("❌ Duplicate image detected. Please upload a new image or use a different one.")
                    else:
                        annotated_image, damage_info = detect_damage_type(image)
                        if damage_info:
                            result_image, pdf_path, displayed_types, total_cost = draw_result(annotated_image, damage_info, image, st.session_state.applicant_name)
                            # Store results in session state
                            st.session_state.original_frame_display = image
                            st.session_state.result_frame_display = result_image
                            st.session_state.displayed_types = displayed_types
                            st.session_state.total_cost = total_cost
                            st.session_state.pdf_path = pdf_path
                        else:
                            st.warning("⚠️ No damage detected in the uploaded image.")
                            st.session_state.original_frame_display = image
                            st.session_state.result_frame_display = image # Display original if no damage
                            st.session_state.displayed_types = []
                            st.session_state.total_cost = 0
                            st.session_state.pdf_path = None

                elif uploaded_file.type.startswith("video"):
                    st.info("⏳ Processing video, this may take a while for longer videos...")
                    original_frame_video, result_frame_video, pdf_path_video, displayed_types_video, total_cost_video = process_video(tmp_path, st.session_state.applicant_name)
                    
                    if result_frame_video is not None:
                        # Store results in session state
                        st.session_state.original_frame_display = original_frame_video
                        st.session_state.result_frame_display = result_frame_video
                        st.session_state.displayed_types = displayed_types_video
                        st.session_state.total_cost = total_cost_video
                        st.session_state.pdf_path = pdf_path_video
                    else:
                        st.warning("⚠️ No significant damage detected in the video or an error occurred during processing.")
                        st.session_state.original_frame_display = original_frame_video if original_frame_video is not None else None
                        st.session_state.result_frame_display = original_frame_video if original_frame_video is not None else None
                        st.session_state.displayed_types = []
                        st.session_state.total_cost = 0
                        st.session_state.pdf_path = None
                
                os.unlink(tmp_path) # Clean up the temporary file
                st.session_state.processing_complete = True

    elif mode == "Use Webcam":
        st.markdown("### 📸 Live Camera Capture")
        st.info("Position your vehicle's damaged area clearly in the camera frame for best results.")
        
        img_file_buffer = st.camera_input("Take a photo of the damage", label_visibility="collapsed")
        
        if img_file_buffer is not None and not st.session_state.processing_complete:
            # Clear previous results if a new image is captured
            if 'last_camera_input_id' not in st.session_state or st.session_state.last_camera_input_id != img_file_buffer.file_id:
                st.session_state.displayed_types = []
                st.session_state.total_cost = 0
                st.session_state.pdf_path = None
                st.session_state.original_frame_display = None
                st.session_state.result_frame_display = None
                st.session_state.last_camera_input_id = img_file_buffer.file_id
                st.session_state.processing_complete = False

            with st.spinner("🔍 Analyzing captured image for damage..."):
                image = Image.open(img_file_buffer)
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                if is_duplicate_frame(frame):
                    st.error("❌ Duplicate frame detected. Please capture a new image.")
                else:
                    annotated_frame, damage_info = detect_damage_type(frame)
                    if damage_info:
                        result_frame, pdf_path, displayed_types, total_cost = draw_result(annotated_frame, damage_info, frame, st.session_state.applicant_name)
                        # Store results in session state
                        st.session_state.original_frame_display = frame
                        st.session_state.result_frame_display = result_frame
                        st.session_state.displayed_types = displayed_types
                        st.session_state.total_cost = total_cost
                        st.session_state.pdf_path = pdf_path
                    else:
                        st.warning("⚠️ No damage detected in the captured image.")
                        st.session_state.original_frame_display = frame
                        st.session_state.result_frame_display = frame # Display original if no damage
                        st.session_state.displayed_types = []
                        st.session_state.total_cost = 0
                        st.session_state.pdf_path = None
                st.session_state.processing_complete = True
else:
    # Use a regular markdown or info box for the initial prompt,
    # and set its color in CSS.
    st.info("Please enter your name to proceed with damage detection.")

# --- Display Results from Session State (This section will always run) ---
if st.session_state.original_frame_display is not None:
    display_results_section(
        st.session_state.original_frame_display,
        st.session_state.result_frame_display,
        st.session_state.displayed_types,
        st.session_state.total_cost,
        st.session_state.pdf_path,
        st.session_state.applicant_name
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; font-size: 0.9em; margin-top: 50px;">
        <p>🚀 Powered by AI Vehicle Damage Detection Technology</p>
        <p>© 2023 AutoAssess Pro. All rights reserved.</p>
    </div>
    """,
    unsafe_allow_html=True
)
