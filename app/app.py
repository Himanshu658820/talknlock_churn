import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "agency_churn_data.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_meta.json"

st.set_page_config(
    page_title="Talknlock Marketing Intelligence",
    layout="wide",
)


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


def build_fallback_model(df: pd.DataFrame):
    """
    Train and save a fallback model if no saved model exists.
    """
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestClassifier

    drop_columns = {"record_id", "client_id", "month", "churn"}
    features = [col for col in df.columns if col not in drop_columns]

    categorical_features = (
        df[features].select_dtypes(include=["object"]).columns.tolist()
    )
    numeric_features = df[features].select_dtypes(include=["number"]).columns.tolist()

    X = df[features]
    y = df["churn"]
    groups = df["client_id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, _ = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(pipeline, MODEL_PATH)

    metadata = {
        "features": features,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "target": "churn",
        "best_model": "FallbackRandomForest",
        "threshold": 0.5,
    }

    META_PATH.write_text(json.dumps(metadata, indent=2))

    return pipeline, metadata


@st.cache_resource
def load_model():
    if MODEL_PATH.exists() and META_PATH.exists():
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(META_PATH.read_text())
        return model, metadata

    df = load_data()

    if df.empty:
        return None, None

    return build_fallback_model(df)


def get_local_shap_contributions(model, input_df: pd.DataFrame):
    """
    Try to get local SHAP contributions for a single prediction.
    Currently supports tree-based final models.
    """
    try:
        import shap

        preprocessor = model.named_steps["preprocessor"]
        final_model = model.named_steps["model"]

        X_transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()

        model_class_name = final_model.__class__.__name__

        if model_class_name in ["RandomForestClassifier", "XGBClassifier"]:
            explainer = shap.TreeExplainer(final_model)
            shap_values = explainer.shap_values(X_transformed)

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            shap_values = np.asarray(shap_values)[0]

            contributions = pd.Series(shap_values, index=feature_names)
            positive = contributions.sort_values(ascending=False).head(5)
            negative = contributions.sort_values(ascending=True).head(5)

            return positive, negative

        return None, None

    except Exception:
        return None, None


def get_global_feature_importance(model):
    """
    Fallback explanation using global feature importance.
    """
    try:
        preprocessor = model.named_steps["preprocessor"]
        final_model = model.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(final_model, "feature_importances_"):
            importance = final_model.feature_importances_
        elif hasattr(final_model, "coef_"):
            importance = np.abs(final_model.coef_[0])
        else:
            return None

        importance_series = pd.Series(importance, index=feature_names)
        return importance_series.sort_values(ascending=False).head(10)

    except Exception:
        return None


model, metadata = load_model()

if model is None or metadata is None:
    st.error(
        "No dataset or model found. Please run `python data/generate_data.py` "
        "and then train the model using the training notebook."
    )
    st.stop()

df = load_data()

st.title("Talknlock Marketing Intelligence System")
st.subheader("Client Churn Risk Prototype")

st.write("""
    This prototype predicts client churn risk using marketing performance,
    ROI, satisfaction, reporting delay, support activity, and tenure.
    """)

st.sidebar.header("Client / Campaign Inputs")

input_values = {}

for feature in metadata["features"]:
    label = feature.replace("_", " ").title()

    if feature in metadata.get("categorical_features", []):
        if not df.empty and feature in df.columns:
            options = sorted(df[feature].dropna().astype(str).unique().tolist())
        else:
            options = ["Unknown"]

        input_values[feature] = st.sidebar.selectbox(label, options)

    else:
        if not df.empty and feature in df.columns:
            default_value = df[feature].median()
            if pd.isna(default_value):
                default_value = 0.0
            else:
                default_value = float(default_value)
        else:
            default_value = 0.0

        if feature == "posting_hour":
            default_hour = int(default_value)
            if default_hour < 0 or default_hour > 23:
                default_hour = 12
            input_values[feature] = st.sidebar.slider(label, 0, 23, default_hour)
        else:
            input_values[feature] = st.sidebar.number_input(
                label,
                value=default_value,
                step=0.01,
            )

input_df = pd.DataFrame([input_values])[metadata["features"]]

try:
    churn_probability = float(model.predict_proba(input_df)[:, 1][0])
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

threshold = float(metadata.get("threshold", 0.5))

predicted_churn = churn_probability >= threshold

if churn_probability >= 0.35:
    risk_level = "High Risk"
elif churn_probability >= 0.15:
    risk_level = "Medium Risk"
else:
    risk_level = "Low Risk"

col1, col2, col3, col4 = st.columns(4)

col1.metric("Churn Probability", f"{churn_probability:.1%}")
col2.metric("Risk Level", risk_level)
col3.metric("Model Threshold", f"{threshold:.2f}")
col4.metric("Predicted Churn", "Yes" if predicted_churn else "No")

st.progress(min(max(churn_probability, 0.0), 1.0))

st.markdown("---")

st.subheader("Recommended Actions")

actions = []

if predicted_churn:
    actions.append(
        "Priority retention outreach: schedule a call with the client within 48 hours."
    )

if input_values.get("satisfaction_score", 10.0) < 6.0:
    actions.append(
        "Client satisfaction is low. Run a client success check-in and ask for direct feedback."
    )

if input_values.get("report_delay_days", 0.0) > 5.0:
    actions.append(
        "Reporting is delayed. Automate or accelerate monthly reporting delivery."
    )

if input_values.get("roi", 0.0) < 0.5:
    actions.append(
        "ROI is weak. Review targeting, offer, landing pages, and budget allocation."
    )

if input_values.get("engagement_rate", 0.0) < 1.0:
    actions.append(
        "Engagement is weak. Test stronger hooks, educational formats, and more relevant topics."
    )

if input_values.get("support_tickets", 0.0) > 3:
    actions.append(
        "Support load is high. Escalate unresolved issues and assign an internal owner."
    )

if len(actions) == 0:
    actions.append(
        "Client appears stable. Maintain current strategy and continue proactive monitoring."
    )

for action in actions:
    st.write(f"- {action}")

st.markdown("---")

st.subheader("Explanation")

positive_contributions, negative_contributions = get_local_shap_contributions(
    model, input_df
)

if positive_contributions is not None and negative_contributions is not None:
    left, right = st.columns(2)

    with left:
        st.write("Top factors increasing churn risk")
        st.dataframe(positive_contributions.rename("SHAP Contribution").to_frame())

    with right:
        st.write("Top factors reducing churn risk")
        st.dataframe(negative_contributions.rename("SHAP Contribution").to_frame())

else:
    st.write(
        "Local SHAP explanation is not available for this model. "
        "Showing global feature importance instead."
    )

    global_importance = get_global_feature_importance(model)

    if global_importance is not None:
        st.dataframe(global_importance.rename("Importance").to_frame())
    else:
        st.info("No explanation is available for this model type.")

st.markdown("---")

with st.expander("View Input Data"):
    st.dataframe(input_df.T.rename(columns={0: "value"}))
