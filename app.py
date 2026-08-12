import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import sklearn.datasets
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =========================================================
# PAGE CONFIG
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
# LOAD AND TRAIN MODEL
# =========================================================

@st.cache_resource
def train_model():

    # Load dataset
    breast_cancer_dataset = sklearn.datasets.load_breast_cancer()

    X = pd.DataFrame(
        breast_cancer_dataset.data,
        columns=breast_cancer_dataset.feature_names
    )

    Y = breast_cancer_dataset.target


    # Train-test split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=2
    )


    # Standardization
    scaler = StandardScaler()

    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)


    # TensorFlow seed
    tf.random.set_seed(3)


    # Neural Network
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30,)),
        tf.keras.layers.Dense(
            20,
            activation="relu"
        ),
        tf.keras.layers.Dense(
            2,
            activation="softmax"
        )
    ])


    # Compile
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )


    # Train
    model.fit(
        X_train_std,
        Y_train,
        validation_split=0.1,
        epochs=10,
        verbose=0
    )


    # Test accuracy
    loss, accuracy = model.evaluate(
        X_test_std,
        Y_test,
        verbose=0
    )


    return (
        model,
        scaler,
        breast_cancer_dataset,
        accuracy
    )


# =========================================================
# START MODEL
# =========================================================

with st.spinner("🧠 Preparing the prediction model..."):

    model, scaler, breast_cancer_dataset, test_accuracy = train_model()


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

### Dataset

**Wisconsin Breast Cancer Dataset**

### Features

30 cell nuclei measurements.

---

### How to Use

1. Enter all 30 measurements.
2. Click **PREDICT**.
3. View the prediction.
4. Check the probability distribution.

---

### ⚠️ Disclaimer

This application is created for educational purposes only and should not be used as a substitute for professional medical diagnosis.
""")


# =========================================================
# MAIN TITLE
# =========================================================

st.title("🩺 Breast Cancer Detection Predictor")

st.markdown(
    "### Enter the cell nuclei measurements below"
)


# =========================================================
# MODEL ACCURACY
# =========================================================

st.success(
    f"Model Test Accuracy: {test_accuracy * 100:.2f}%"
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
    # MEAN VALUES
    # -----------------------------------------------------

    with col1:

        st.subheader("📊 Mean Values")

        for i in range(10):

            value = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}"
            )

            feature_values.append(value)


    # -----------------------------------------------------
    # STANDARD ERROR
    # -----------------------------------------------------

    with col2:

        st.subheader("📈 Standard Error")

        for i in range(10, 20):

            value = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}"
            )

            feature_values.append(value)


    # -----------------------------------------------------
    # WORST VALUES
    # -----------------------------------------------------

    with col3:

        st.subheader("🔴 Worst Values")

        for i in range(20, 30):

            value = st.number_input(
                feature_names_clean[i],
                min_value=0.0,
                value=0.0,
                format="%.6f",
                key=f"feature_{i}"
            )

            feature_values.append(value)


# =========================================================
# VISUALIZATION
# =========================================================

with tab2:

    st.subheader("📊 Feature Visualization")

    if any(v != 0.0 for v in feature_values):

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
- **Preprocessing:** StandardScaler
- **Epochs:** 10
""")


    with col2:

        st.markdown("""
### Architecture

- **Input Layer:** 30 features
- **Hidden Layer:** 20 neurons
- **Activation:** ReLU
- **Output Layer:** 2 neurons
- **Activation:** Softmax
- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
""")


# =========================================================
# PREDICTION BUTTON
# =========================================================

st.divider()


col1, col2, col3 = st.columns(
    [1, 2, 1]
)


with col2:

    predict_button = st.button(
        "🔍 PREDICT",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    if any(v == 0.0 for v in feature_values):

        st.warning(
            "⚠️ Please enter values for all 30 features."
        )

    else:

        with st.spinner(
            "🧠 Analyzing... Please wait"
        ):

            # Convert input to DataFrame
            input_df = pd.DataFrame(
                [feature_values],
                columns=feature_names
            )


            # Standardize
            input_std = scaler.transform(
                input_df
            )


            # Predict
            prediction = model.predict(
                input_std,
                verbose=0
            )


            # Class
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
        # RESULT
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
                    f"""
                    ✅ BENIGN

                    Non-cancerous tumor

                    Confidence: {confidence:.2f}%
                    """
                )

            else:

                st.error(
                    f"""
                    ⚠️ MALIGNANT

                    Cancerous tumor

                    Confidence: {confidence:.2f}%
                    """
                )


        # =================================================
        # PROBABILITIES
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


        st.info(
            "💡 This prediction is generated by a neural "
            "network trained on the Wisconsin Breast Cancer "
            "Dataset. It is intended for educational purposes "
            "and is not a medical diagnosis."
        )
