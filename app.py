import streamlit as st
import plotly.express as px
import pandas as pd
from utils.predict import (
    load_model,
    predict_image,
    load_tensorflow_models,
    load_tensorflow_model,
    predict_tensorflow_image
)
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="DermaAI | Skin Cancer Detection",
    page_icon="🔬",
    layout="wide"
)

# Initialize Application Navigation
if "current_page" not in st.session_state:
    st.session_state.current_page = "welcome"

# Load Custom CNN Model
@st.cache_resource
def get_custom_cnn():
    model, label_map, checkpoint, device = load_model()
    return model, label_map, checkpoint, device

custom_model, custom_label_map, custom_checkpoint, custom_device = get_custom_cnn()

# Load TensorFlow Models
@st.cache_resource
def get_tensorflow_model(model_name):
    return load_tensorflow_model(model_name)


# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f0fdfa 0%, #f8fafc 55%, #eef2ff 100%);
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #0f766e, #164e63);
    padding: 45px 35px;
    border-radius: 24px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #d9fffa;
    font-size: 17px;
}

.feature-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #dbeafe;
    box-shadow: 0 5px 18px rgba(15, 23, 42, 0.06);
    min-height: 150px;
}

.feature-card h3 {
    color: #0f766e;
}

.feature-card p {
    color: #475569;
}

.section-title {
    color: #164e63;
    font-size: 25px;
    font-weight: 700;
    margin-top: 25px;
}

.upload-box {
    background: white;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #ccfbf1;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 30px 0 10px 0;
}

/* Get Started Button */
.stButton > button {
    background: linear-gradient(135deg, #123B56, #267D91);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-size: 18px;
    font-weight: 600;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #0D2E45, #1B6578);
    color: white !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(18, 59, 86, 0.25);
}

/* Prediction Results Styling */
.prediction-results {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE5EA;
    color: #1F2937 !important;
}

.prediction-results h2,
.prediction-results h3,
.prediction-results p,
.prediction-results span,
.prediction-results strong {
    color: #1F2937 !important;
}
</style>
""", unsafe_allow_html=True)



# ==============================
# Welcome Page
# ==============================

if st.session_state.current_page == "welcome":
    st.write("Current Page: WELCOME")
    # Hero Section
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #123B56, #267D91);
            padding: 55px 30px;
            border-radius: 20px;
            text-align: center;
            color: white;
        ">
            <h1 style="color: white; font-size: 48px;">
                🔬 Welcome to DermaAI
            </h1>
            <h2 style="color: white;">
                AI-Powered Skin Lesion Classification
            </h2>
            <p style="font-size: 18px; color: #F0F9FF;">
                An intelligent Deep Learning application designed
                to classify skin lesion images into seven categories.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # About the Project
    st.markdown(
        "<h3 style='color:#123B56;'>About Our Project</h3>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <p style="font-size:17px; color:#263746;">
        DermaAI is a Deep Learning-based graduation project
        that explores the classification of skin lesion images
        using different CNN architectures.
    </p>
    """, unsafe_allow_html=True)

    st.write("")

    # Application Features
    st.markdown(
        "<h3 style='color:#123B56;'>What Can You Do?</h3>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background:white; padding:25px; border-radius:15px;
                    min-height:150px; border:1px solid #D1E5EA;">
            <h3 style="color:#123B56;">📤 Upload</h3>
            <p style="color:#263746; font-size:16px;">
                Upload a skin lesion image.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:white; padding:25px; border-radius:15px;
                    min-height:150px; border:1px solid #D1E5EA;">
            <h3 style="color:#123B56;">🤖 Analyze</h3>
            <p style="color:#263746; font-size:16px;">
                Choose a Deep Learning model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background:white; padding:25px; border-radius:15px;
                    min-height:150px; border:1px solid #D1E5EA;">
            <h3 style="color:#123B56;">📊 Compare</h3>
            <p style="color:#263746; font-size:16px;">
                Compare predictions from different models.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Medical Disclaimer
    st.warning(
        "Educational and research purposes only. "
        "This application is not a medical diagnostic tool. "
        "Please consult a qualified dermatologist for medical advice."
    )

    st.write("")

    # Get Started Button
    if st.button("🚀 Get Started", use_container_width=True):

        st.session_state.current_page = "analysis"

        st.rerun()


# ==============================
# Analysis Page
# ==============================
elif st.session_state.current_page == "analysis":
    st.write("Current Page: ANALYSIS")
        # Back to Welcome Button
    if st.button("⬅️ Back to Welcome"):
        st.session_state.current_page = "welcome"
        st.rerun()
    # Hero Section
    st.markdown("""
    <div class="hero">
        <h1>🔬 DermaAI</h1>
        <h2>AI-Powered Skin Lesion Analysis</h2>
        <p>
            An intelligent deep learning system designed to
            classify skin lesion images into seven categories.
        </p>
    </div>
    """, unsafe_allow_html=True)


    # Features Section
    st.markdown(
        '<div class="section-title">✨ What Our System Offers</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 Deep Learning</h3>
            <p>Advanced CNN architectures for skin lesion image classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📊 Smart Analysis</h3>
            <p>Model predictions and confidence scores in one place.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>🖼️ Image Upload</h3>
            <p>Upload a skin lesion image to prepare it for AI analysis.</p>
        </div>
        """, unsafe_allow_html=True)


    # Image Upload Section

    # Upload Image Section
    st.markdown(
        '<div class="section-title">📤 Upload Your Skin Lesion Image</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p style="color:#263746; font-size:17px; font-weight:500;">'
        'Choose an image in JPG, JPEG, or PNG format.</p>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        st.success("Image uploaded successfully!")

        st.image(
            uploaded_file,
            caption="Uploaded Skin Lesion Image",
            width=400
        )

        st.info(
             "Your image is ready for analysis. "
            "Choose your preferred Deep Learning model below."
        )


    # Choose the analysis mode
    st.divider()

    st.markdown(
        "<h2 style='color:#1F2937; font-size:35px;'>"
        "🤖 Choose Analysis Mode</h2>",
        unsafe_allow_html=True
    )

    # Analysis Mode Title
    st.markdown(
        "<p style='color: #1F2937; font-size: 15px; font-weight: bold;'>"
        "How would you like to analyze the image?</p>",
        unsafe_allow_html=True
    )

    # Style Radio Button Text
    st.markdown("""
    <style>
    .stRadio div[role="radiogroup"] label p {
        color: #1F2937 !important;
        font-size: 17px !important;
        font-weight: 600 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    analysis_mode = st.radio(
        "Analysis Method",
        ["Single Model", "Compare All Models"],
        horizontal=True,
        label_visibility="collapsed"
    )

    if analysis_mode == "Single Model":

        st.markdown(
            "<p style='color:#1F2937; font-size:18px; "
            "font-weight:600;'>Choose a Deep Learning Model</p>",
            unsafe_allow_html=True
        )

        selected_model = st.selectbox(
            "Select Model",
            [
                "Custom CNN",
                "VGG16",
                "ResNet50",
                "MobileNetV2",
                "DenseNet121",
                "EfficientNetB0",
                "InceptionV3"
            ],
            label_visibility="collapsed"
        )

        st.success(f"Selected Model: {selected_model}")
        if st.button("🔍 Analyze Image", use_container_width=True):

            if uploaded_file is None:
                st.warning("Please upload an image first.")

            elif selected_model in [
                "Custom CNN",
                "VGG16",
                "ResNet50",
                "MobileNetV2",
                "DenseNet121",
                "EfficientNetB0",
                "InceptionV3"
            ]:

                try:
                    # Read the uploaded image
                    image = Image.open(uploaded_file).convert("RGB")

                    # Display uploaded image
                    st.image(image, caption="Uploaded Image", width=300)

                    # Make prediction based on selected model
                    if selected_model == "Custom CNN":

                        result = predict_image(
                            image,
                            custom_model,
                            custom_label_map,
                            custom_checkpoint,
                            custom_device
                        )
                    else:
                        model = get_tensorflow_model(selected_model)
                        result = predict_tensorflow_image(image, model, selected_model)

                    # Store prediction results in session state
                    st.session_state["prediction_result"] = result
                    st.session_state["selected_model"] = selected_model

                    # Display prediction results
                    st.success("Analysis Completed Successfully!")

                    st.markdown("""
                    <div style="
                        background-color: #FFFFFF;
                        padding: 30px;
                        border-radius: 15px;
                        border: 1px solid #CBD5E1;
                        margin: 15px;
                        color: #111827;
                    ">
                        <h2 style="color: #123B56; margin-bottom: 15px;">
                            Prediction Results
                        </h2>
                    </div>
                    """, unsafe_allow_html=True)

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown(f"""
                        <div style="
                            background-color: #EAF6FF;
                            padding: 24px;
                            border: 1px solid #BFDBFE;
                            height: 250px;
                            box-sizing: border-box;
                            border-radius: 12px;  
                            color: #111827;
                            display: flex;
                            flex-direction: column;
                            justify-content: flex-start;
                        ">
                            <p style="color: #374151; font-weight: bold; font-size: 18px;">Predicted Class</p>
                            <h2 style="color: #123B56; font-size: 36px; margin: 12px 0;">{result["predicted_class"]}</h2>
                            <p style="color: #111827; font-weight: bold; font-size: 19px;">{result["predicted_name"]}</p>
                            <p style="color: #374151; font-size: 17px;">{result["predicted_name_ar"]}</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown(f"""
                        <div style="
                            background-color: #EAF6FF;
                            padding: 24px;
                            border: 1px solid #BFDBFE;
                            min-height: 250px;
                            box-sizing: border-box;
                            border-radius: 12px;
                            color: #111827;
                            display: flex;
                            flex-direction: column;
                            justify-content: flex-start;
                        ">
                            <p style="color: #374151; font-weight: bold; font-size: 18px;">
                                Model Confidence
                            </p>
                            <h2 style="color: #0F766E; font-size: 36px; margin: 12px 0;">
                                {result["confidence"]:.2f}%
                            </h2>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("""
                    <div style="
                        background-color: #FFF7ED;
                        padding: 15px;
                        border-radius: 10px;
                        border-left: 5px solid #EA580C;
                        margin-top: 15px;
                        color: #7C2D12;
                    ">
                        <strong>Educational Disclaimer</strong>
                        <p style="color: #7C2D12; margin-bottom: 0;">
                            This application is designed for educational and research
                            purposes only. It is not a medical diagnostic tool.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)


                except Exception as e:
                    st.error(f"Prediction Error: {e}")

            
            else:
                st.info(
                    f"🚧 {selected_model} is not integrated yet. "
                    "Please wait until the trained model files are available."
                )

        # Results Section
        st.divider()

        st.markdown(
            "<h2 style='color:#164e63;'>📊 Analysis Results</h2>",
            unsafe_allow_html=True
        )

        # Check if prediction results are available
        if "prediction_result" in st.session_state:

            result = st.session_state["prediction_result"]
            current_model = st.session_state["selected_model"]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div style="background:#E0F2FE; padding:20px;
                            border-radius:15px; text-align:center;
                            border:1px solid #BAE6FD; min-height:125px;">
                    <h4 style="color:#164E63;">Predicted Class</h4>
                    <h3 style="color:#0F766E;">{result["predicted_class"]}</h3>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div style="background:#E0F2FE; padding:20px;
                            border-radius:15px; text-align:center;
                            border:1px solid #BAE6FD; min-height:125px;">
                    <h4 style="color:#164E63;">Confidence Score</h4>
                    <h3 style="color:#0F766E;">{result["confidence"]:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div style="background:#E0F2FE; padding:20px;
                            border-radius:15px; text-align:center;
                            border:1px solid #BAE6FD; min-height:125px;">
                    <h4 style="color:#164E63;">Selected Model</h4>
                    <h3 style="color:#0F766E;">{current_model}</h3>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div style="
                background-color: #FFFFFF;
                padding: 15px 20px;
                border-radius: 12px;
                border: 1px solid #CBD5E1;
                border-left: 5px solid #267D91;
                margin-top: 18px;
                color: #111827;
            ">
                <p style="
                    color: #111827;
                    font-size: 15px;
                    font-weight: 600;
                    margin: 0;
                ">
                    Results are generated by the selected AI model
                    for educational and research purposes only.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            col1, col2, col3 = st.columns(3)

            with col1:
                st.info("Predicted Class: Waiting for Model")

            with col2:
                st.info("Confidence Score: -- %")

            with col3:
                st.info(f"Selected Model: {selected_model}")

    
    elif analysis_mode == "Compare All Models":

        st.markdown(
            "<h2 style='color:#164e63;'>📊 Model Comparison</h2>",
            unsafe_allow_html=True
        )

        st.markdown("""
            <p style="
                color: #123B56;
                font-size: 17px;
                font-weight: 500;
            ">
                Compare the predictions of all available Deep Learning models.
            </p>
            """, unsafe_allow_html=True)

        # Available models
        available_models = [
            "Custom CNN",
            "VGG16",
            "ResNet50",
            "MobileNetV2",
            "DenseNet121",
            "EfficientNetB0",
            "InceptionV3"
        ]

        # Models that are not integrated yet
        coming_soon_models = []

        # Display available models
        for model_name in available_models:
            st.markdown(
                f"""
                <div style="
                    background:white;
                    padding:12px;
                    border-radius:12px;
                    margin-bottom:8px;
                    border:1px solid #D1E5EA;
                ">
                    <h4 style="color:#123B56;">🤖 {model_name}</h4>
                    <p style="color:#16A34A;">✓ Integrated and Ready</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Display models coming soon
        for model_name in coming_soon_models:
            st.markdown(
                f"""
                <div style="
                    background:#F8FAFC;
                    padding:12px;
                    border-radius:12px;
                    margin-bottom:8px;
                    border:1px solid #D1E5EA;
                ">
                    <h4 style="color:#123B56;">🤖 {model_name}</h4>
                    <p style="color:#64748B;">Coming Soon...</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Compare button
        if st.button("🔍 Compare Models", use_container_width=True):

            if uploaded_file is None:
                st.warning("Please upload an image first.")

            else:
                image = Image.open(uploaded_file).convert("RGB")

                comparison_results = {}

            # Run predictions
            status_message = st.empty()
            status_message.markdown("""
                <p style="
                    color: #164e63;
                    font-size: 17px;
                    font-weight: 600;
                    background-color: #E0F2F1;
                    padding: 12px;
                    border-radius: 8px;
                ">
                    🔬 Running predictions using all available models...
                    Please wait while DermaAI analyzes your image.
                </p>
                """, unsafe_allow_html=True)

            with st.spinner("Please wait..."):

                for model_name in available_models:

                    try:
                        if model_name == "Custom CNN":

                            result = predict_image(
                                image,
                                custom_model,
                                custom_label_map,
                                custom_checkpoint,
                                custom_device
                            )

                        else:
                            model = get_tensorflow_model(model_name)

                            result = predict_tensorflow_image(
                                image,
                                model,
                                model_name
                            )

                        comparison_results[model_name] = result

                    except Exception as e:
                        st.error(
                            f"Error running {model_name}: {str(e)}"
                        )

                status_message.empty()

            # Display comparison results
            if comparison_results:

                st.markdown("---")
                st.markdown(
                    "<h3 style='color:#164e63;'>📈 Comparison Results</h3>",
                    unsafe_allow_html=True
                )

                # Prepare comparison table
                comparison_data = []

                for model_name, result in comparison_results.items():

                    comparison_data.append({
                        "Model": model_name,
                        "Predicted Class": result["predicted_class"],
                        "Predicted Name": result["predicted_name"],
                        "Confidence (%)": round(result["confidence"], 2)
                    })

                # Display comparison table
                st.dataframe(
                    comparison_data,
                    use_container_width=True,
                    hide_index=True
                )


                # Confidence Comparison Chart
                st.markdown(
                    "<h3 style='color:#164e63;'>📊 Confidence Comparison</h3>",
                    unsafe_allow_html=True
                )
                # Prepare confidence data
                confidence_df = pd.DataFrame(comparison_data)

                # Create Plotly chart
                fig = px.bar(
                    confidence_df,
                    x="Model",
                    y="Confidence (%)",
                    text="Confidence (%)",
                    color_discrete_sequence=["#0F766E"],
                    range_y=[0, 115]
                )

                fig.update_traces(
                    texttemplate="%{text:.2f}%",
                    textposition="outside",
                    marker_line_width=0
                )

                fig.update_layout(
                    height=800,

                    plot_bgcolor="white",
                    paper_bgcolor="white",

                    font=dict(
                        family="Arial",
                        color="#000000",
                        size=15
                    ),

                    xaxis_title=dict(
                        text="Deep Learning Models",
                        font=dict(color="#000000", size=16)
                    ),

                    yaxis_title=dict(
                        text="Confidence (%)",
                        font=dict(color="#000000", size=16)
                    ),

                    yaxis=dict(
                        range=[0, 115],
                        ticksuffix="%",
                        dtick=10,
                        showgrid=True,
                        gridcolor="#E2E8F0",
                        tickfont=dict(color="#000000", size=13),
                        title_font=dict(color="#000000", size=16),
                        showline=True,
                        linecolor="#000000"
                    ),

                    xaxis=dict(
                        showgrid=False,
                        tickfont=dict(color="#000000", size=14),
                        title_font=dict(color="#000000", size=16),
                        showline=True,
                        linecolor="#000000"
                    ),

                    showlegend=False,

                    margin=dict(
                        t=60,
                        b=80,
                        l=70,
                        r=40
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )




    # Footer
    st.markdown("""
    <div class="footer">
        <p>DermaAI | NTI Graduation Project</p>
        <p>AI for Healthcare Research and Education</p>
    </div>
    """, unsafe_allow_html=True)
