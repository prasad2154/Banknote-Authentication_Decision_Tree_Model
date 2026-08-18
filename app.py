import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Banknote Authentication | Decision Tree",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #f8f9fa;
    border: 1px solid #e5e7eb;
    padding: 15px;
    border-radius: 12px;
}

.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 15px;
}

.metric-title {
    font-size: 14px;
    opacity: 0.9;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
}

.info-card {
    padding: 20px;
    border-radius: 15px;
    background-color: #f8f9fa;
    border: 1px solid #e5e7eb;
    margin-bottom: 15px;
}

.success-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #e8f5e9;
    border-left: 5px solid #2e7d32;
}

.warning-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #fff8e1;
    border-left: 5px solid #f9a825;
}

.danger-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #ffebee;
    border-left: 5px solid #c62828;
}

.header {
    font-size: 40px;
    font-weight: 700;
    margin-bottom: 5px;
}

.sub-header {
    font-size: 18px;
    color: #6b7280;
    margin-bottom: 25px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="header">🌳 Banknote Authentication</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Decision Tree Classification Dashboard'
    '</div>',
    unsafe_allow_html=True
)

# ============================================================
# LOAD DATASET
# ============================================================

DATA_FILE = "banknotes (1).csv"

if not os.path.exists(DATA_FILE):

    st.error(
        f"❌ Dataset not found: {DATA_FILE}"
    )

    st.info(
        "Place the CSV file in the same folder as app.py."
    )

    st.stop()

df = pd.read_csv(DATA_FILE)

# ============================================================
# IDENTIFY TARGET
# ============================================================

if "Class" not in df.columns:

    st.error(
        "❌ Target column 'Class' was not found in the dataset."
    )

    st.write("Available columns:", df.columns.tolist())

    st.stop()

FEATURES = [col for col in df.columns if col != "Class"]

X = df[FEATURES]
y = df["Class"]

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Model Settings")

st.sidebar.markdown("---")

test_size = st.sidebar.slider(
    "Test Size",
    min_value=0.10,
    max_value=0.40,
    value=0.20,
    step=0.05
)

criterion = st.sidebar.selectbox(
    "Splitting Criterion",
    ["gini", "entropy", "log_loss"]
)

max_depth_option = st.sidebar.selectbox(
    "Maximum Tree Depth",
    ["None", 3, 5, 7, 10, 15, 20]
)

if max_depth_option == "None":
    max_depth = None
else:
    max_depth = int(max_depth_option)

min_samples_split = st.sidebar.slider(
    "Minimum Samples Split",
    min_value=2,
    max_value=20,
    value=2
)

min_samples_leaf = st.sidebar.slider(
    "Minimum Samples Leaf",
    min_value=1,
    max_value=10,
    value=1
)

random_state = st.sidebar.number_input(
    "Random State",
    min_value=0,
    max_value=999,
    value=42
)

st.sidebar.markdown("---")

train_button = st.sidebar.button(
    "🚀 Train Decision Tree",
    use_container_width=True
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Decision Trees do not require feature scaling because "
    "they split data using feature thresholds."
)

# ============================================================
# SESSION STATE
# ============================================================

if "model" not in st.session_state:
    st.session_state.model = None

if "X_train" not in st.session_state:
    st.session_state.X_train = None

if "X_test" not in st.session_state:
    st.session_state.X_test = None

if "y_train" not in st.session_state:
    st.session_state.y_train = None

if "y_test" not in st.session_state:
    st.session_state.y_test = None

if "y_pred" not in st.session_state:
    st.session_state.y_pred = None

if "y_prob" not in st.session_state:
    st.session_state.y_prob = None

# ============================================================
# NAVIGATION
# ============================================================

page = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Dashboard",
        "🔍 Dataset Explorer",
        "📊 EDA",
        "🌳 Decision Tree",
        "📈 Model Evaluation",
        "🔮 Prediction"
    ]
)

# ============================================================
# TRAIN MODEL
# ============================================================

if train_button:

    with st.spinner("Training Decision Tree model..."):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)[:, 1]

        st.session_state.model = model
        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        st.session_state.y_pred = y_pred
        st.session_state.y_prob = y_prob

    st.success("✅ Decision Tree trained successfully!")

# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.subheader("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Records",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Features",
            len(FEATURES)
        )

    with col3:
        st.metric(
            "Target Classes",
            df["Class"].nunique()
        )

    with col4:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    st.markdown("---")

    st.subheader("🎯 Machine Learning Problem")

    st.markdown("""
    **Objective:**  
    Predict whether a banknote is authentic or potentially forged
    using the statistical features extracted from the banknote image.

    **Algorithm:** Decision Tree Classifier

    **Problem Type:** Binary Classification

    **Target Variable:** `Class`
    """)

    st.markdown("---")

    st.subheader("📋 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Input Features")

        for feature in FEATURES:
            st.write(f"• {feature}")

    with col2:

        st.markdown("### Target Variable")

        st.write("🎯 Class")

        st.write(
            f"Number of classes: {df['Class'].nunique()}"
        )

        st.write(
            "Class distribution:"
        )

        st.dataframe(
            df["Class"].value_counts().rename("Count"),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("📊 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# ============================================================
# DATASET EXPLORER
# ============================================================

elif page == "🔍 Dataset Explorer":

    st.subheader("🔍 Dataset Explorer")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📄 Data",
            "📋 Information",
            "📊 Statistics",
            "⚠️ Data Quality"
        ]
    )

    with tab1:

        st.dataframe(
            df,
            use_container_width=True,
            height=500
        )

    with tab2:

        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Non-Null Count": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": [
                df[col].nunique()
                for col in df.columns
            ]
        })

        st.dataframe(
            info_df,
            use_container_width=True
        )

    with tab3:

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )

    with tab4:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        with col2:

            st.metric(
                "Duplicate Rows",
                int(df.duplicated().sum())
            )

        st.subheader("Missing Values by Column")

        st.dataframe(
            df.isnull().sum().rename("Missing Values"),
            use_container_width=True
        )

# ============================================================
# EDA
# ============================================================

elif page == "📊 EDA":

    st.subheader("📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Target Distribution",
            "📦 Feature Distribution",
            "🔥 Correlation",
            "📈 Feature vs Class"
        ]
    )

    with tab1:

        class_counts = df["Class"].value_counts()

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.barplot(
            x=class_counts.index.astype(str),
            y=class_counts.values,
            ax=ax
        )

        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title("Banknote Class Distribution")

        st.pyplot(fig)

    with tab2:

        selected_feature = st.selectbox(
            "Select Feature",
            FEATURES
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.histplot(
            data=df,
            x=selected_feature,
            kde=True,
            ax=ax
        )

        ax.set_title(
            f"Distribution of {selected_feature}"
        )

        st.pyplot(fig)

    with tab3:

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        correlation = df.corr(
            numeric_only=True
        )

        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            ax=ax
        )

        ax.set_title("Correlation Matrix")

        st.pyplot(fig)

    with tab4:

        selected_feature = st.selectbox(
            "Choose Feature",
            FEATURES,
            key="feature_class"
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        sns.boxplot(
            data=df,
            x="Class",
            y=selected_feature,
            ax=ax
        )

        ax.set_title(
            f"{selected_feature} vs Class"
        )

        st.pyplot(fig)

# ============================================================
# DECISION TREE
# ============================================================

elif page == "🌳 Decision Tree":

    st.subheader("🌳 Decision Tree Model")

    if st.session_state.model is None:

        st.warning(
            "⚠️ Train the model using the sidebar first."
        )

        st.stop()

    model = st.session_state.model

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Tree Depth",
            model.get_depth()
        )

    with col2:
        st.metric(
            "Number of Leaves",
            model.get_n_leaves()
        )

    with col3:
        st.metric(
            "Number of Nodes",
            model.tree_.node_count
        )

    st.markdown("---")

    st.subheader("🌳 Decision Tree Visualization")

    fig, ax = plt.subplots(
        figsize=(24, 12)
    )

    plot_tree(
        model,
        feature_names=FEATURES,
        class_names=[
            str(c)
            for c in model.classes_
        ],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("🌟 Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    col1, col2 = st.columns(2)

    with col1:

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    with col2:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            ax=ax
        )

        ax.set_title(
            "Feature Importance"
        )

        st.pyplot(fig)

    st.markdown("---")

    st.subheader("📝 Decision Rules")

    rules = export_text(
        model,
        feature_names=FEATURES
    )

    st.code(
        rules,
        language="text"
    )

# ============================================================
# MODEL EVALUATION
# ============================================================

elif page == "📈 Model Evaluation":

    st.subheader("📈 Model Performance")

    if st.session_state.model is None:

        st.warning(
            "⚠️ Train the model using the sidebar first."
        )

        st.stop()

    model = st.session_state.model
    y_test = st.session_state.y_test
    y_pred = st.session_state.y_pred
    y_prob = st.session_state.y_prob

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_prob
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

    with col5:
        st.metric(
            "ROC-AUC",
            f"{auc:.4f}"
        )

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔲 Confusion Matrix",
            "📄 Classification Report",
            "📈 ROC Curve",
            "🔄 Cross Validation"
        ]
    )

    with tab1:

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                "Class 0",
                "Class 1"
            ],
            yticklabels=[
                "Class 0",
                "Class 1"
            ],
            ax=ax
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_title(
            "Confusion Matrix"
        )

        st.pyplot(fig)

    with tab2:

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(
            report
        ).transpose()

        st.dataframe(
            report_df.round(4),
            use_container_width=True
        )

    with tab3:

        fpr, tpr, thresholds = roc_curve(
            y_test,
            y_prob
        )

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.plot(
            fpr,
            tpr,
            label=f"Decision Tree AUC = {auc:.3f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        ax.set_xlabel(
            "False Positive Rate"
        )

        ax.set_ylabel(
            "True Positive Rate"
        )

        ax.set_title(
            "ROC Curve"
        )

        ax.legend()

        st.pyplot(fig)

    with tab4:

        cv = cross_val_score(
            model,
            X,
            y,
            cv=5,
            scoring="accuracy"
        )

        cv_df = pd.DataFrame({
            "Fold": [
                f"Fold {i+1}"
                for i in range(5)
            ],
            "Accuracy": cv
        })

        st.dataframe(
            cv_df,
            use_container_width=True
        )

        st.metric(
            "Mean CV Accuracy",
            f"{cv.mean() * 100:.2f}%"
        )

        st.metric(
            "CV Standard Deviation",
            f"{cv.std():.4f}"
        )

# ============================================================
# PREDICTION
# ============================================================

elif page == "🔮 Prediction":

    st.subheader("🔮 Banknote Authenticity Prediction")

    if st.session_state.model is None:

        st.warning(
            "⚠️ Please train the Decision Tree model first."
        )

        st.stop()

    model = st.session_state.model

    st.markdown(
        """
        Enter the four banknote measurements below
        and the trained Decision Tree will predict the class.
        """
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        variance = st.number_input(
            "Variance",
            value=float(X["Variance"].median()),
            format="%.6f"
        )

        skewness = st.number_input(
            "Skewness",
            value=float(X["Skewness"].median()),
            format="%.6f"
        )

    with col2:

        curtosis = st.number_input(
            "Curtosis",
            value=float(X["Curtosis"].median()),
            format="%.6f"
        )

        entropy = st.number_input(
            "Entropy",
            value=float(X["Entropy"].median()),
            format="%.6f"
        )

    st.markdown("---")

    if st.button(
        "🔍 Predict Banknote",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "Variance": [variance],
            "Skewness": [skewness],
            "Curtosis": [curtosis],
            "Entropy": [entropy]
        })

        prediction = model.predict(
            input_data
        )[0]

        probability = model.predict_proba(
            input_data
        )[0]

        confidence = max(probability) * 100

        st.markdown("---")

        if prediction == 1:

            st.success(
                "### ✅ Prediction: Class 1"
            )

            st.info(
                f"Model Confidence: {confidence:.2f}%"
            )

        else:

            st.warning(
                "### ⚠️ Prediction: Class 0"
            )

            st.info(
                f"Model Confidence: {confidence:.2f}%"
            )

        st.subheader("Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Class": [
                f"Class {c}"
                for c in model.classes_
            ],
            "Probability": probability
        })

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        )

        st.dataframe(
            probability_df.style.format({
                "Probability": "{:.2f}%"
            }),
            use_container_width=True
        )

        st.progress(
            float(confidence / 100)
        )

# ============================================================
# FOOTER
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "🌳 Banknote Authentication ML Project"
)

st.sidebar.caption(
    "Built with Python + Scikit-learn + Streamlit"
)