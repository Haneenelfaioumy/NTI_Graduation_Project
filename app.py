import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="DermaAI | Skin Cancer Detection",
    page_icon="🔬",
    layout="wide"
)

# Initialize Application Navigation
if "current_page" not in st.session_state:
    st.session_state.current_page = "welcome"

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
            "Model integration will be available after the trained models "
            "are delivered by the team."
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
                "DenseNet121"
            ],
            label_visibility="collapsed"
        )

        st.success(f"Selected Model: {selected_model}")
        if st.button("🔍 Analyze Image", use_container_width=True):

            if uploaded_file is None:
                st.warning("Please upload an image first.")

            else:
                st.info(
                    f"You selected {selected_model}. "
                    "Model integration is coming soon!"
                )

        # Results Section
        st.divider()

        st.markdown(
            "<h2 style='color:#164e63;'>📊 Analysis Results</h2>",
            unsafe_allow_html=True
        )

                # Prediction Results Layout
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div style="background:#E0F2FE; padding:20px;
                        border-radius:15px; text-align:center;">
                <h4 style="color:#164E63;">Predicted Class</h4>
                <h3 style="color:#0F766E;">Waiting for Model</h3>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div style="background:#E0F2FE; padding:20px;
                        border-radius:15px; text-align:center;">
                <h4 style="color:#164E63;">Confidence Score</h4>
                <h3 style="color:#0F766E;">-- %</h3>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div style="background:#E0F2FE; padding:20px;
                        border-radius:15px; text-align:center;">
                <h4 style="color:#164E63;">Selected Model</h4>
                <h3 style="color:#0F766E;">{selected_model}</h3>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "Prediction values will be displayed after trained model integration."
        )

    elif analysis_mode == "Compare All Models":
        st.markdown(
            "<h2 style='color:#164e63;'>📊 Model Comparison</h2>",
            unsafe_allow_html=True
        )

        st.write(
            "Compare the predictions of all available Deep Learning models."
        )

        models = [
            "Custom CNN",
            "VGG16",
            "ResNet50",
            "MobileNetV2",
            "DenseNet121"
        ]

        for model in models:
            st.markdown(
                f"""
                <div style="
                    background:white;
                    padding:15px;
                    border-radius:12px;
                    margin-bottom:10px;
                    border:1px solid #D1E5EA;
                ">
                    <h4 style="color:#123B56;">🤖 {model}</h4>
                    <p style="color:#475569;">
                        Waiting for trained model integration...
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.button("🔍 Compare Models", use_container_width=True):
            if uploaded_file is None:
                st.warning("Please upload an image first.")
            else:
                st.info(
                    "Model comparison will be available "
                    "after connecting the trained models."
                )


    # Footer
    st.markdown("""
    <div class="footer">
        <p>DermaAI | NTI Graduation Project</p>
        <p>AI for Healthcare Research and Education</p>
    </div>
    """, unsafe_allow_html=True)
