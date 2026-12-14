"""Page 2: Model Comparison & Why We Chose Our Final Model."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui_helpers import render_corner_logos  # noqa: E402

ROOT = APP_DIR.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="Model Comparison", page_icon="🤖", layout="wide")
render_corner_logos()
st.title("🤖 Model Comparison & Selection")
st.caption("Chronological 5-fold expanding-window cross-validation and out-of-sample holdout evaluation.")


def load_csv(filename: str) -> pd.DataFrame:
    path = MODELS_DIR / filename if (MODELS_DIR / filename).exists() else DATA_DIR / filename
    return pd.read_csv(path)


comp = load_csv("model_comparison.csv")
imp = load_csv("feature_importance.csv")

# Highlight selected models dynamically
selected_rows = comp[comp["selected"] == True]  # noqa: E712
cols = st.columns(len(selected_rows))
for col, (_, row) in zip(cols, selected_rows.iterrows()):
    col.metric(
        label=f"Selected {row['target']} Model",
        value=row["model"],
        delta=f"CV AUC {row['cv_roc_auc_mean']:.3f} | Holdout F1 {row['holdout_f1']:.3f}",
    )

st.subheader("Why We Chose This Model")
st.markdown(
    """
- **Highest Cross-Validation ROC-AUC**: Models are selected strictly using **5-fold expanding-window time-series cross-validation** (never leaking holdout data into selection).
- **Non-Linear Feature Interactions**: Tree ensembles capture interactions between volatility, momentum (`return_21d`), RSI, and moving-average ratios (`price_to_sma50`, `vol_ratio`) better than a linear baseline.
- **Balanced Class Weighting**: Because >2% moves happen in ~28–30% of 5-day windows, `class_weight="balanced"` prevents the model from ignoring minority signals and dramatically improves **Recall and F1**.
- **Low Variance & Overfitting Control**: Shallow trees (`max_depth=4`, `min_samples_leaf=50`) keep cross-validation standard deviation low across market regimes.
"""
)

st.subheader("Full Model Comparison Table")
st.dataframe(comp, use_container_width=True, hide_index=True)

# Visual Comparison
c1, c2 = st.columns(2)
with c1:
    fig_auc = px.bar(
        comp,
        x="model",
        y="cv_roc_auc_mean",
        error_y="cv_roc_auc_std",
        color="target",
        barmode="group",
        template="plotly_dark",
        title="Cross-Validation ROC-AUC (± SD)",
        labels={"cv_roc_auc_mean": "Mean CV ROC-AUC", "model": "Model"},
        color_discrete_map={"Risk": "#FF5252", "Opportunity": "#00D4AA"},
    )
    fig_auc.update_yaxes(range=[0.45, 0.70])
    st.plotly_chart(fig_auc, use_container_width=True)

with c2:
    fig_f1 = px.bar(
        comp,
        x="model",
        y="holdout_f1",
        color="target",
        barmode="group",
        template="plotly_dark",
        title="Holdout F1 Score",
        labels={"holdout_f1": "Holdout F1", "model": "Model"},
        color_discrete_map={"Risk": "#FF5252", "Opportunity": "#00D4AA"},
    )
    st.plotly_chart(fig_f1, use_container_width=True)

st.subheader("Permutation Feature Importance (Holdout ROC-AUC Drop)")
target_choice = st.radio("Target", sorted(imp["target"].unique()), horizontal=True)
imp_sub = imp[imp["target"] == target_choice].sort_values("auc_drop_mean", ascending=True)
fig_imp = px.bar(
    imp_sub,
    x="auc_drop_mean",
    y="feature",
    error_x="auc_drop_std",
    orientation="h",
    template="plotly_dark",
    title=f"Feature Importance — {target_choice} ({imp_sub['model'].iloc[0]})",
    labels={"auc_drop_mean": "Mean ROC-AUC Drop on Permutation", "feature": "Feature"},
    color="auc_drop_mean",
    color_continuous_scale="Tealgrn",
)
st.plotly_chart(fig_imp, use_container_width=True)
