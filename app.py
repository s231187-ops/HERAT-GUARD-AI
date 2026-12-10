
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Heart Failure Dashboard",
    layout="wide"
)

# Custom dashboard styling

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FC;
    }

    [data-testid="stSidebar"] {
        background-color: #142D4E;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    h1 {
        color: #142D4E;
        font-weight: 800;
    }

    h2, h3 {
        color: #24527A;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #DCE5F0;
    }

    div[data-testid="stDataFrame"] {
        background-color: white;
    }
</style>
""", unsafe_allow_html=True)

# Load dataset
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")

# Dashboard title
st.title(" Heart Failure Survival & Biomarker Dashboard")
st.markdown("### Exploratory analysis of heart failure clinical records")


# Sidebar
st.sidebar.title("Dashboard Navigation")
page = st.sidebar.radio(
    "Select a section",
    ["Overview", "Data Analysis", "Visualizations", "Model Performance", "Prediction Explorer", "Linear Regression", "About Project"]
)
   
# Overview page


    
if page == "Overview":

    st.title("Heart Failure Survival & Biomarker Dashboard")
    st.caption("Clinical Data Intelligence | Dataset Overview")

    # Basic dataset information
    total_records = len(df)
    total_features = len(df.columns) - 1
    death_events = int(df["DEATH_EVENT"].sum())
    missing_values = int(df.isnull().sum().sum())

    # KPI cards
    st.markdown("""
    <style>
    .overview-card {
        padding: 22px;
        border-radius: 15px;
        min-height: 125px;
        border: 1px solid rgba(120,150,180,0.2);
        box-shadow: 0 4px 15px rgba(20,45,78,0.06);
    }
    .overview-label {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }
    .overview-value {
        font-size: 32px;
        font-weight: 750;
        margin: 0;
    }
    </style>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    cards = [
        (c1, "TOTAL RECORDS", total_records, "#E8F1FC", "#24527A"),
        (c2, "TOTAL FEATURES", total_features, "#E5F4F0", "#237B68"),
        (c3, "DEATH EVENTS", death_events, "#FBEAEA", "#B6535B"),
        (c4, "MISSING VALUES", missing_values, "#F7F0E3", "#99702C")
    ]

    for col, label, value, bg, fg in cards:
        with col:
            st.markdown(f"""
            <div class="overview-card" style="background:{bg};">
                <p class="overview-label" style="color:{fg};">
                    {label}
                </p>
                <p class="overview-value" style="color:{fg};">
                    {value}
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Outcome distribution chart
    left, right = st.columns([1.7, 1])

    with left:
        st.markdown("### Death Event Distribution")
        st.caption("Distribution of recorded clinical outcomes")

        counts = df["DEATH_EVENT"].value_counts().reindex(
            [0, 1], fill_value=0
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))

        bars = ax.bar(
            ["No Death Event", "Death Event"],
            counts.values,
            color=["#55A99B", "#D98282"],
            width=0.48
        )

        ax.set_ylabel("Number of Records")
        ax.set_xlabel("")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_alpha(0.2)
        ax.spines["bottom"].set_alpha(0.2)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold"
            )

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("### Dataset Summary")

        st.markdown(f"""
        <div style="
            background: #EAF0F7;
            padding: 24px;
            border-radius: 16px;
            min-height: 280px;
            border: 1px solid #DCE5EF;
        ">
            <p style="color:#60758A;font-size:12px;
            font-weight:700;letter-spacing:1px;">
                DATASET DIMENSIONS
            </p>
            <h1 style="color:#193B5B;font-size:35px;">
                {df.shape[0]} × {df.shape[1]}
            </h1>
            <p style="color:#60758A;">
                Rows × Columns
            </p>
            <hr style="border:0;border-top:1px solid #CFDCE8;">
            <p style="color:#60758A;font-size:12px;">
                TARGET VARIABLE
            </p>
            <h3 style="color:#24527A;">
                DEATH_EVENT
            </h3>
            <p style="color:#60758A;font-size:13px;">
                Clinical outcome classification
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Data Analysis page

# Data Analysis page
elif page == "Data Analysis":

    st.header("Clinical Data Analysis")
    st.caption("Explore clinical variables and statistical patterns")

    # Feature selection
    st.markdown("### Feature Exploration")

    feature = st.selectbox(
        "Choose a clinical feature",
        df.select_dtypes(include="number").columns
    )

    feature_data = df[feature]

    # Statistical cards
    st.markdown(f"### Statistical Profile: {feature}")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Mean", f"{feature_data.mean():.2f}")
    c2.metric("Median", f"{feature_data.median():.2f}")
    c3.metric("Minimum", f"{feature_data.min():.2f}")
    c4.metric("Maximum", f"{feature_data.max():.2f}")

    # Detailed statistics
    left, right = st.columns([1, 1.5])

    with left:
        st.markdown("### Descriptive Statistics")
        st.dataframe(
            feature_data.describe().to_frame("Value"),
            use_container_width=True
        )

    with right:
        st.markdown("### Feature Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=df,
            x=feature,
            kde=True,
            color="#3979A8",
            ax=ax
        )

        ax.set_title(f"Distribution of {feature}")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # Interactive filter
    st.markdown("### Interactive Clinical Records Filter")

    min_age = int(df["age"].min())
    max_age = int(df["age"].max())

    age_range = st.slider(
        "Select patient age range",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age)
    )

    filtered_df = df[
        (df["age"] >= age_range[0]) &
        (df["age"] <= age_range[1])
    ]

    st.write("")

    # Filtered record cards
    c1, c2, c3 = st.columns(3)

    c1.metric("Filtered Records", len(filtered_df))
    c2.metric(
        "No Recorded Event",
        int((filtered_df["DEATH_EVENT"] == 0).sum())
    )
    c3.metric(
        "Recorded Events",
        int((filtered_df["DEATH_EVENT"] == 1).sum())
    )

    # Filtered outcome chart and table
    left, right = st.columns([1, 1.5])

    with left:
        st.markdown("### Outcome Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.countplot(
            data=filtered_df,
            x="DEATH_EVENT",
            hue="DEATH_EVENT",
            palette=["#55A99A", "#DB7777"],
            legend=False,
            ax=ax
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No event", "Recorded event"])
        ax.set_xlabel("Clinical Outcome")

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Filtered Records")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=300
        )

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Filtered Dataset",
        data=csv,
        file_name="heart_failure_filtered_data.csv",
        mime="text/csv"
    )

# Visualizations page

elif page == "Visualizations":

    st.header("Data Visualizations")
    st.caption("Clinical patterns, patient characteristics and outcome relationships")

    # Consistent chart theme
    sns.set_theme(
        style="white",
        context="notebook",
        font_scale=0.95
    )

    COLORS = {
        "background": "#FFFFFF",
        "grid": "#E8EEF2",
        "blue": "#244B68",
        "teal": "#35A6A0",
        "coral": "#E58B7B",
        "text": "#263B4A",
        "muted": "#718391"
    }

    def style_axis(ax):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DCE5EA")
        ax.spines["bottom"].set_color("#DCE5EA")
        ax.tick_params(colors=COLORS["muted"])
        ax.xaxis.label.set_color(COLORS["text"])
        ax.yaxis.label.set_color(COLORS["text"])
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
        ax.set_axisbelow(True)

    # 01 OUTCOME DISTRIBUTION
    st.subheader("01  Patient Outcome Distribution")
    st.caption("Distribution of recorded patient outcomes")

    fig, ax = plt.subplots(figsize=(11, 4.2))

    sns.countplot(
        data=df,
        x="DEATH_EVENT",
        hue="DEATH_EVENT",
        palette=["#35A6A0", "#E58B7B"],
        legend=False,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No recorded event", "Recorded event"])
    ax.set_xlabel("Patient Outcome")
    ax.set_ylabel("Number of Patients")
    style_axis(ax)

    for container in ax.containers:
        ax.bar_label(container, padding=5, fontsize=10)

    sns.despine()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    # 02 AGE DISTRIBUTION
    st.subheader("02  Patient Age Distribution")
    st.caption("Age profile across the complete dataset")

    fig, ax = plt.subplots(figsize=(11, 4.2))

    sns.histplot(
        data=df,
        x="age",
        bins=20,
        kde=True,
        color="#35A6A0",
        edgecolor="white",
        alpha=0.8,
        ax=ax
    )

    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Number of Patients")
    style_axis(ax)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    # 03 CLINICAL COMPARISON
    st.subheader("03  Clinical Feature Comparison")
    st.caption("Comparing clinical measurements across patient outcomes")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("**Ejection Fraction**")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.boxplot(
            data=df,
            x="DEATH_EVENT",
            y="ejection_fraction",
            hue="DEATH_EVENT",
            palette=["#35A6A0", "#E58B7B"],
            legend=False,
            width=0.5,
            ax=ax
        )

        ax.set_xticklabels(["No event", "Recorded event"])
        ax.set_xlabel("Patient Outcome")
        ax.set_ylabel("Ejection Fraction")
        style_axis(ax)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.markdown("**Serum Creatinine**")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.boxplot(
            data=df,
            x="DEATH_EVENT",
            y="serum_creatinine",
            hue="DEATH_EVENT",
            palette=["#35A6A0", "#E58B7B"],
            legend=False,
            width=0.5,
            ax=ax
        )

        ax.set_xticklabels(["No event", "Recorded event"])
        ax.set_xlabel("Patient Outcome")
        ax.set_ylabel("Serum Creatinine")
        style_axis(ax)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    # 04 CORRELATION HEATMAP
     
    # 04 CORRELATION MATRIX
    st.subheader("04  Clinical Features Correlation Matrix")
    st.caption("Relationship between numerical clinical features")

    correlation = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(13, 10))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.7,
        linecolor="white",
        annot_kws={"size": 9},
        cbar_kws={
            "shrink": 0.8,
            "label": "Correlation Coefficient"
        },
        ax=ax
    )

    ax.set_title(
        "Correlation Matrix of Clinical Features",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.tick_params(axis="x", rotation=45, labelsize=9, pad=10)
    ax.tick_params(axis="y", rotation=0, labelsize=9, pad=10)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "Values range from -1 to +1. "
        "Positive values indicate positive association, "
        "negative values indicate negative association, "
        "and values near zero indicate weak linear association."
    )


elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Evaluating Logistic Regression and Random Forest "
        "using the heart failure clinical records dataset."
    )

    features = ["age", "ejection_fraction", "serum_creatinine"]

    X = df[features]
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    # Logistic Regression
    logistic_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)
    )

    logistic_model.fit(X_train, y_train)
    logistic_pred = logistic_model.predict(X_test)

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        class_weight="balanced",
        random_state=42
    )

    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # Model selection
    selected_model = st.selectbox(
        "Choose a model",
        ["Logistic Regression", "Random Forest"]
    )

    if selected_model == "Logistic Regression":
        predictions = logistic_pred
    else:
        predictions = rf_pred

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No event", "Recorded event"],
        yticklabels=["No event", "Recorded event"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    st.info(
        "These are educational model evaluations on a small historical "
        "dataset, not clinically validated predictions."
    )

    st.subheader("Random Forest Feature Importance")

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_
    }).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Clinical Features")

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(importance, use_container_width=True)

elif page == "Prediction Explorer":

    st.header("Heart Failure Outcome Explorer")

    st.write(
        "Enter three clinical features to explore the "
        "classification produced by the Logistic Regression model."
    )

    st.info(
        "Educational demonstration only. This output is not "
        "a medical diagnosis or a prediction of an individual's survival."
    )

    # Train the three-feature model using the dataset
    features = ["age", "ejection_fraction", "serum_creatinine"]

    X = df[features]
    y = df["DEATH_EVENT"]

    prediction_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)
    )

    prediction_model.fit(X, y)

    st.subheader("Enter Clinical Values")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=float(df["age"].min()),
            max_value=float(df["age"].max()),
            value=60.0,
            step=1.0
        )

    with col2:
        ejection_fraction = st.number_input(
            "Ejection Fraction",
            min_value=float(df["ejection_fraction"].min()),
            max_value=float(df["ejection_fraction"].max()),
            value=35.0,
            step=1.0
        )

    with col3:
        serum_creatinine = st.number_input(
            "Serum Creatinine",
            min_value=float(df["serum_creatinine"].min()),
            max_value=float(df["serum_creatinine"].max()),
            value=1.5,
            step=0.1
        )

    if st.button("Classify Outcome"):

        input_data = pd.DataFrame(
            [[age, ejection_fraction, serum_creatinine]],
            columns=features
        )

        prediction = prediction_model.predict(input_data)[0]

        probabilities = prediction_model.predict_proba(input_data)[0]

        st.subheader("Model Output")

        if prediction == 1:
            st.warning(
                "Predicted class: 1 — Recorded death-event category"
            )
        else:
            st.success(
                "Predicted class: 0 — No recorded death-event category"
            )

        st.write(
            "Model probability for class 0:",
            f"{probabilities[0] * 100:.2f}%"
        )

        st.write(
            "Model probability for class 1:",
            f"{probabilities[1] * 100:.2f}%"
        )


elif page == "Linear Regression":

    st.header("Linear Regression Analysis")

    st.write(
        "Exploring the relationship between Age and Ejection Fraction."
    )

    X_lr = df[["age"]]
    y_lr = df["ejection_fraction"]

    X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(
        X_lr,
        y_lr,
        test_size=0.2,
        random_state=42
    )

    linear_model = LinearRegression()
    linear_model.fit(X_train_lr, y_train_lr)

    lr_pred = linear_model.predict(X_test_lr)

    # Evaluation metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "R² Score",
        f"{r2_score(y_test_lr, lr_pred):.3f}"
    )

    col2.metric(
        "Mean Absolute Error",
        f"{mean_absolute_error(y_test_lr, lr_pred):.2f}"
    )

    col3.metric(
        "Mean Squared Error",
        f"{mean_squared_error(y_test_lr, lr_pred):.2f}"
    )

    # Actual vs predicted values
    st.subheader("Actual vs Predicted Ejection Fraction")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        X_test_lr["age"],
        y_test_lr,
        label="Actual values"
    )

    ax.scatter(
        X_test_lr["age"],
        lr_pred,
        label="Predicted values"
    )

    ax.set_xlabel("Age")
    ax.set_ylabel("Ejection Fraction")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "This is an exploratory regression analysis, "
        "not a clinical prediction."
    )


elif page == "About Project":

    st.header("About the Project")

    st.subheader("Heart Failure Survival & Biomarker Dashboard")

    st.write("""
    This project explores the Heart Failure Clinical Records Dataset
    using statistical analysis, data visualization and machine learning.
    """)

    st.subheader("Dataset Information")

    st.write("""
    - Source: UCI Machine Learning Repository
    - Total records: 299
    - Input features: 12
    - Target variable: DEATH_EVENT
    """)

    st.subheader("Algorithms Used")

    st.write("""
    1. Logistic Regression
    2. Random Forest Classification
    3. Linear Regression
    """)

    st.subheader("Statistical Methods")

    st.write("""
    - Descriptive statistics
    - Independent-samples t-tests
    - Correlation analysis
    """)

    st.subheader("Project Objectives")

    st.write("""
    - Explore clinical features in historical heart failure records.
    - Identify statistical associations between variables.
    - Compare classification algorithms.
    - Visualize patterns using an interactive dashboard.
    """)

    st.subheader("Limitations")

    st.warning("""
    This dataset contains only 299 historical records.
    The models are educational experiments and are not clinically
    validated for diagnosis or individual survival prediction.
    """)

