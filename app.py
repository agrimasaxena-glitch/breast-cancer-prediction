import streamlit as st
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
import sklearn.datasets
import plotly.graph_objects as go


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    padding: 0rem 1rem;
}

.stButton > button {
    width: 100%;
    font-size: 1.2rem;
    font-weight: bold;
}

.result-box {
    padding: 20px;
    border-radius: 10px;
    margin: 10px 0;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND SCALER
# =========================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "breast_cancer_model.keras",
        compile=False
    )

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


try:

    model, scaler = load_model()
    model_loaded = True

except Exception as e:

    st.error("⚠️ Error loading model")

    st.code(str(e))

    st.info(
        "Make sure breast_cancer_model.keras and scaler.pkl "
        "are present in the same directory."
    )

    model_loaded = False


# =========================================================
# LOAD FEATURE NAMES
# =========================================================

breast_cancer_dataset = sklearn.datasets.load_breast_cancer()

feature_names = breast_cancer_dataset.feature_names

feature_names_clean = [
    name.replace("_", " ").title()
    for name in feature_names
]


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/96/000000/breast.png",
        width=80
    )

    st.title("🩺 About")

    st.markdown("""
### Breast Cancer Detection

This application uses a **Neural Network** to predict whether a breast tumor is:

- ✅ **Benign** — Non-cancerous
- ⚠️ **Malignant** — Cancerous

### Model

- **Type:** Neural Network
- **Features:** 30
- **Dataset:** Wisconsin Breast Cancer Dataset
- **Scaler:** StandardScaler

---

### How to Use

1. Enter all 30 measurements.
2. Click **PREDICT**.
3. View the prediction.
4. Check the probability distribution.

---

### ⚠️ Disclaimer

This application is created for **educational purposes only**.

It should not be used as a substitute for professional medical diagnosis.
""")


# =========================================================
# MAIN TITLE
# =========================================================

st.title("🩺 Breast Cancer Detection Predictor")

st.markdown(
    "### Enter the cell nuclei measurements below"
)


# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3 = st.tabs(
    [
        "📝 Input Features",
        "📊 Visualization",
        "ℹ️ Model Info"
    ]
)


# =========================================================
# INPUT FEATURES
# =========================================================

feature_values = []


with tab1:

    st.subheader("Enter Patient Measurements")

    col1, col2, col3 = st.columns(3)


    # -----------------------------------------------------
    # MEAN FEATURES
    # -----------------------------------------------------

    with col1:

        st.subheader("📊 Mean Values")

        for i in range(10):

            val = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}",
                help=feature_names_clean[i]
            )

            feature_values.append(val)


    # -----------------------------------------------------
    # STANDARD ERROR
    # -----------------------------------------------------

    with col2:

        st.subheader("📈 Standard Error")

        for i in range(10, 20):

            val = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}",
                help=feature_names_clean[i]
            )

            feature_values.append(val)


    # -----------------------------------------------------
    # WORST FEATURES
    # -----------------------------------------------------

    with col3:

        st.subheader("🔴 Worst Values")

        for i in range(20, 30):

            val = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}",
                help=feature_names_clean[i]
            )

            feature_values.append(val)


# =========================================================
# VISUALIZATION
# =========================================================

with tab2:

    st.subheader("📊 Feature Visualization")

    if any(v != 0.0 for v in feature_values):

        # Create three separate groups
        mean_values = feature_values[:10]
        error_values = feature_values[10:20]
        worst_values = feature_values[20:30]

        fig = go.Figure()


        fig.add_trace(
            go.Scatterpolar(
                r=mean_values,
                theta=feature_names_clean[:10],
                fill="toself",
                name="Mean Features"
            )
        )


        fig.add_trace(
            go.Scatterpolar(
                r=error_values,
                theta=feature_names_clean[10:20],
                fill="toself",
                name="Standard Error"
            )
        )


        fig.add_trace(
            go.Scatterpolar(
                r=worst_values,
                theta=feature_names_clean[20:30],
                fill="toself",
                name="Worst Features"
            )
        )


        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True
                )
            ),
            showlegend=True,
            height=600
        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "👆 Enter values in the Input Features tab "
            "to see the visualization."
        )


# =========================================================
# MODEL INFORMATION
# =========================================================

with tab3:

    st.subheader("🧠 Model Architecture")

    col1, col2 = st.columns(2)


    with col1:

        st.markdown("""
### Model Details

- **Model Type:** Neural Network
- **Framework:** TensorFlow / Keras
- **Dataset:** Wisconsin Breast Cancer Dataset
- **Input Features:** 30
- **Scaler:** StandardScaler
""")


    with col2:

        st.markdown("""
### Architecture

- **Input Layer:** 30 features
- **Hidden Layer:** 20 neurons
- **Activation:** ReLU
- **Output Layer:** 2 neurons
- **Output Activation:** Softmax
- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Epochs:** 10
""")


# =========================================================
# PREDICTION BUTTON
# =========================================================

st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col2:

    predict_button = st.button(
        "🔍 PREDICT",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    if not model_loaded:

        st.error(
            "❌ Model could not be loaded."
        )

    elif any(v == 0.0 for v in feature_values):

        st.warning(
            "⚠️ Please enter values for all 30 features."
        )

    else:

        with st.spinner(
            "🧠 Analyzing... Please wait"
        ):

            # Convert input to numpy array
            features_array = np.array(
                feature_values
            ).reshape(1, -1)


            # Convert to DataFrame
            features_df = pd.DataFrame(
                features_array,
                columns=feature_names
            )


            # Standardize
            features_std = scaler.transform(
                features_df
            )


            # Prediction
            prediction = model.predict(
                features_std,
                verbose=0
            )


            # Get class
            predicted_class = np.argmax(
                prediction,
                axis=1
            )[0]


            # Probabilities
            malignant_probability = float(
                prediction[0][0]
            )

            benign_probability = float(
                prediction[0][1]
            )


            confidence = max(
                malignant_probability,
                benign_probability
            ) * 100


        # =================================================
        # RESULTS
        # =================================================

        st.divider()

        st.subheader(
            "📋 Prediction Results"
        )


        col1, col2, col3 = st.columns(
            [1, 2, 1]
        )


        with col2:

            if predicted_class == 1:

                st.success(
                    f"✅ BENIGN\n\n"
                    f"Non-cancerous tumor\n\n"
                    f"Confidence: {confidence:.2f}%"
                )

            else:

                st.error(
                    f"⚠️ MALIGNANT\n\n"
                    f"Cancerous tumor\n\n"
                    f"Confidence: {confidence:.2f}%"
                )


        # =================================================
        # PROBABILITY DISTRIBUTION
        # =================================================

        st.subheader(
            "📊 Probability Distribution"
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "🟢 Benign Probability",
                f"{benign_probability * 100:.2f}%"
            )

            st.progress(
                benign_probability
            )


        with col2:

            st.metric(
                "🔴 Malignant Probability",
                f"{malignant_probability * 100:.2f}%"
            )

            st.progress(
                malignant_probability
            )


        # =================================================
        # PREDICTION HISTORY
        # =================================================

        if "history" not in st.session_state:

            st.session_state.history = []


        st.session_state.history.append(
            {
                "Benign Probability":
                    f"{benign_probability * 100:.2f}%",

                "Malignant Probability":
                    f"{malignant_probability * 100:.2f}%",

                "Prediction":
                    "Benign"
                    if predicted_class == 1
                    else "Malignant"
            }
        )


        st.info(
            "💡 This prediction is generated by a neural "
            "network trained on the Wisconsin Breast Cancer "
            "Dataset. This result is for educational purposes "
            "and should not be considered a medical diagnosis."
        )


# =========================================================
# HISTORY
# =========================================================

if (
    "history" in st.session_state
    and len(st.session_state.history) > 0
):

    with st.expander(
        "📜 Prediction History"
    ):

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )