import streamlit as st
import pandas as pd
import joblib
import os
from typing import List, Dict

# Local imports
from ml_service_recommender.train import train_pipeline
from ml_service_recommender.data_loader import train_test_split_simple
from ml_service_recommender.evaluate import evaluate_classification

# Prediction / recommendation functions 
from ml_service_recommender.predict import predict_from_row

# Try robust import of the richer recommend function
try:
    from ml_service_recommender.predict import predict_with_recommendations
except Exception:
    try:
        from ml_service_recommender.predict import recommend_services as predict_with_recommendations
    except Exception:
        predict_with_recommendations = None  # fallback; we'll still allow basic prediction

# ============================================================
# Page config & theme hints
# ============================================================
st.set_page_config(
    page_title="AI Service Recommender",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Small CSS for card-like appearance and dark-ish accents (optional)
st.markdown(
    """
    <style>
    .service-card {
        border-radius: 8px;
        padding: 12px;
        background-color: #0f1720;
        border: 1px solid #233447;
        margin-bottom: 12px;
    }
    .service-title { color: #7dd3fc; font-size: 18px; margin-bottom: 6px; }
    .service-meta { color: #cbd5e1; font-size: 13px; margin-bottom: 8px; }
    .explain { color: #e2e8f0; font-size: 14px; margin-bottom: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# Constants
# ============================================================
PIPELINE_PATH = "streamlit_pipeline.joblib"
LABEL_ENCODER_PATH = "streamlit_pipeline.label_encoder.joblib"

# ============================================================
# Sidebar: dataset upload, preview, train controls
# ============================================================
st.sidebar.title("Control Panel")

uploaded_file = st.sidebar.file_uploader("Upload dataset (CSV)", type=["csv"])
use_sample = st.sidebar.checkbox("Use project CSV if available", value=True)

df = None
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Uploaded dataset loaded.")
    except Exception as e:
        st.sidebar.error(f"Failed to read uploaded CSV: {e}")
elif use_sample and os.path.exists("service_recommendation_data.csv"):
    try:
        df = pd.read_csv("service_recommendation_data.csv")
        st.sidebar.info("Loaded project CSV.")
    except Exception as e:
        st.sidebar.error(f"Failed to load project CSV: {e}")

if df is not None:
    st.sidebar.markdown("**Data preview**")
    st.sidebar.dataframe(df.head(6))

st.sidebar.markdown("---")
st.sidebar.markdown("**Training**")
train_btn = st.sidebar.button("Train model")

if train_btn:
    if df is None:
        st.sidebar.error("Upload or enable the project CSV to train.")
    else:
        # Save cleaned CSV for training code that expects a path
        df.to_csv("cleaned_streamlit_dataset.csv", index=False)
        st.sidebar.info("Starting training...")
        with st.spinner("Training model — this may take a minute..."):
            try:
                pipeline_path = train_pipeline(
                    csv_path="cleaned_streamlit_dataset.csv",
                    target="Match_Quality",
                    text_features=None,
                    model_name="gb",
                    save_path=PIPELINE_PATH,
                    tfidf_max_features=0
                )
                st.sidebar.success("Model trained and saved.")
                # Evaluate quickly
                X_train, X_test, y_train, y_test = train_test_split_simple(df, "Match_Quality")
                metrics = evaluate_classification(
                    pipeline_path,
                    X_test,
                    y_test,
                    label_encoder_path=LABEL_ENCODER_PATH
                )
                st.sidebar.subheader("Metrics")
                st.sidebar.json(metrics)
            except Exception as e:
                st.sidebar.error(f"Training failed: {e}")

st.sidebar.markdown("---")
if st.sidebar.button("Reset saved model files"):
    for p in [PIPELINE_PATH, LABEL_ENCODER_PATH]:
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    st.sidebar.success("Deleted saved model files (if any).")

# ============================================================
# Main: title, description and input area
# ============================================================
st.title("ML-Powered Service Recommender")
st.caption("Get personalized service recommendations with match scores and short explanations.")

# Input area (keeps your previous inputs and ordering)
st.header("Your preferences")

col1, col2 = st.columns(2)
with col1:
    business_type = st.selectbox(
        "Business Type",
        options=sorted(df["Target_Business_Type"].unique().tolist()) if df is not None and "Target_Business_Type" in df.columns else ["Retail", "IT", "Healthcare", "Finance", "Education", "Other"]
    )
    price_category = st.selectbox(
        "Price Category",
        options=sorted(df["Price_Category"].unique().tolist()) if df is not None and "Price_Category" in df.columns else ["Low", "Medium", "High"]
    )

with col2:
    language_support = st.selectbox(
        "Language Support",
        options=sorted(df["Language_Support"].unique().tolist()) if df is not None and "Language_Support" in df.columns else ["English", "Hindi", "Both"]
    )
    location_area = st.selectbox(
        "Location / Availability",
        options=sorted(df["Location_Area"].unique().tolist()) if df is not None and "Location_Area" in df.columns else ["Remote", "Urban", "Semi-Urban", "Rural"]
    )

# Buttons row
btn_col1, btn_col2, btn_col3 = st.columns([1,1,1])
with btn_col1:
    predict_btn = st.button("Generate Match Quality")
with btn_col2:
    recommend_btn = st.button("Recommend Top Services")


# Prepare user row dict to feed into pipeline/ranking
user_row = {
    "Target_Business_Type": business_type,
    "Price_Category": price_category,
    "Language_Support": language_support,
    "Location_Area": location_area,
}

# ============================================================
# Tabs: Prediction vs Recommendations
# ============================================================
tab1, tab2 = st.tabs(["Prediction", "Recommendations"])

# ----------------------------
# Tab 1: Prediction
# ----------------------------
with tab1:
    st.subheader("Match Quality Prediction")
    if predict_btn:
        if not os.path.exists(PIPELINE_PATH) or not os.path.exists(LABEL_ENCODER_PATH):
            st.error("Model files not found. Train the model first in the sidebar.")
        else:
            with st.spinner("Generating prediction..."):
                try:
                    preds, probs = predict_from_row(
                        pipeline_path=PIPELINE_PATH,
                        label_encoder_path=LABEL_ENCODER_PATH,
                        row=user_row
                    )
                    pred_label = preds[0]
                    st.metric("Predicted Match Quality", pred_label)
                    if probs is not None:
                        # find column order for label encoder: assume Low/Medium/High
                        try:
                            prob_df = pd.DataFrame(probs, columns=["Low", "Medium", "High"])
                        except Exception:
                            # If columns unknown, show raw
                            prob_df = pd.DataFrame(probs)
                        st.subheader("Confidence Scores")
                        st.table(prob_df.T if prob_df.shape[0] == 1 else prob_df)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# ----------------------------
# Tab 2: Recommendations
# ----------------------------
with tab2:
    st.subheader("Top Recommendations")
    if recommend_btn:
        if df is None:
            st.error("Please upload or load a dataset first (sidebar).")
        else:
            with st.spinner("Finding top services..."):
                try:
                    # use rich recommend function if available
                    if predict_with_recommendations is not None:
                        # signature: predict_with_recommendations(df, user_row, pipeline_path, label_encoder_path)
                        try:
                            model_quality, probs, top_services = predict_with_recommendations(
                                df, user_row, PIPELINE_PATH, LABEL_ENCODER_PATH
                            )
                        except TypeError:
                            # alternate signature (pipeline_path, label_encoder_path, row, df)
                            model_quality, probs, top_services = predict_with_recommendations(
                                pipeline_path=PIPELINE_PATH,
                                label_encoder_path=LABEL_ENCODER_PATH,
                                row=user_row,
                                df=df,
                                top_n=3
                            )
                    else:
                        # Fallback: run model prediction + simple filter
                        preds, probs = predict_from_row(
                            pipeline_path=PIPELINE_PATH if os.path.exists(PIPELINE_PATH) else None,
                            label_encoder_path=LABEL_ENCODER_PATH if os.path.exists(LABEL_ENCODER_PATH) else None,
                            row=user_row
                        )
                        model_quality = preds[0] if preds is not None else None
                        # basic filtered list
                        filtered = df[
                            (df["Target_Business_Type"] == business_type) &
                            (df["Price_Category"] == price_category) &
                            (df["Language_Support"] == language_support) &
                            (df["Location_Area"] == location_area)
                        ]
                        # fallback top services: those with Match_Quality == model_quality else top by frequency
                        if model_quality is not None:
                            top_services = filtered[filtered["Match_Quality"] == model_quality].head(3).to_dict("records")
                        else:
                            top_services = filtered.head(3).to_dict("records")

                    # Display results
                    if not top_services:
                        st.info("No recommended services found for these preferences.")
                    else:
                        # Top-level summary
                        if model_quality is not None:
                            st.markdown(f"**Model predicted match quality:** {model_quality}")
                        if probs is not None:
                            try:
                                prob_df = pd.DataFrame(probs, columns=["Low", "Medium", "High"])
                                st.write("Confidence:", prob_df.T if prob_df.shape[0] == 1 else prob_df)
                            except Exception:
                                pass

                        # Show top services as cards
                        for svc in top_services:
                            # svc might be a dict or DataFrame row
                            if isinstance(svc, pd.Series):
                                svc = svc.to_dict()
                            name = svc.get("Service_Name") or svc.get("service_name") or svc.get("name", "Unknown Service")
                            score = svc.get("Score") or svc.get("Final_Score") or round(svc.get("score", 0), 3)
                            quality = svc.get("Quality") or svc.get("Match_Quality") or svc.get("MatchQuality", "Unknown")

                            explanation = svc.get("Explanation")
                            # Explanation may be dict containing 'feature_reasons' and 'description_reason'
                            feature_reasons = []
                            desc_reason = None
                            if isinstance(explanation, dict):
                                feature_reasons = explanation.get("feature_reasons", [])
                                desc_reason = explanation.get("description_reason", None)
                            elif isinstance(explanation, list):
                                feature_reasons = explanation
                            elif isinstance(explanation, str):
                                desc_reason = explanation

                            # render card
                            st.markdown(f"<div class='service-card'>", unsafe_allow_html=True)
                            st.markdown(f"<div class='service-title'>{name}</div>", unsafe_allow_html=True)
                            st.markdown(f"<div class='service-meta'>Score: {score} &nbsp; | &nbsp; Quality: {quality}</div>", unsafe_allow_html=True)
                            if feature_reasons:
                                st.markdown("<div class='explain'><strong>Why this matches:</strong></div>", unsafe_allow_html=True)
                                for r in feature_reasons:
                                    st.markdown(f"- {r}")
                            if desc_reason:
                                st.markdown(f"<div class='explain'><strong>Service insight:</strong> {desc_reason}</div>", unsafe_allow_html=True)
                            st.markdown("</div>", unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Recommendation failed: {e}")

# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown("<p style='text-align:center;color:gray;'>ML Service Recommender • Built with Streamlit</p>", unsafe_allow_html=True)
