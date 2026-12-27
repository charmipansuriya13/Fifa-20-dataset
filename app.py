import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="FIFA 20 Player Clustering",
    page_icon="⚽",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "fifa20_clustering_model.pkl"

CLUSTER_NAMES = {
    0: "Defensive & Physical Players",
    1: "Fast Attacking Players",
    2: "Developing Players",
    3: "All-Round Attacking Players"
}

CLUSTER_DESCRIPTIONS = {
    0: "Strong physical attributes and defensive ability.",
    1: "Good speed and dribbling, suitable for fast attacks.",
    2: "Comparatively lower ratings across many selected attributes.",
    3: "Strong attacking, technical and physical attributes."
}

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

st.title("⚽ FIFA 20 Player Clustering")
st.write(
    "Predict the playing-style cluster of a new player using your "
    "trained K-Means machine-learning model."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Put fifa20_clustering_model.pkl "
        "in the same folder as app.py. Follow the README instructions "
        "to export it from your Jupyter notebook."
    )
    st.stop()

try:
    bundle = load_bundle()
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    medians = bundle["medians"]
    minimums = bundle.get("min_values", {})
    maximums = bundle.get("max_values", {})
except Exception as error:
    st.error(f"Could not load the model bundle: {error}")
    st.stop()

if len(features) != len(getattr(scaler, "center_", features)):
    st.warning("Please check that the saved scaler and feature list match.")

st.caption(f"Model inputs: {len(features)} player attributes")
st.divider()

# ---------------- PREDICTION FUNCTION ----------------
def predict_players(input_df):
    """Prepare unseen rows and predict their K-Means cluster."""
    missing = [column for column in features if column not in input_df.columns]
    if missing:
        raise ValueError(
            "The uploaded file is missing these required columns: "
            + ", ".join(missing)
        )

    # Keep exactly the training columns and their original order.
    prepared = input_df[features].copy()

    # Convert input columns to numeric; invalid values become missing.
    for column in features:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    # Fill missing values using medians calculated from training data.
    for column in features:
        prepared[column] = prepared[column].fillna(medians[column])

    scaled = scaler.transform(prepared)
    labels = model.predict(scaled)

    result = input_df.copy()
    result["Predicted_Cluster"] = labels
    result["Predicted_Player_Type"] = [
        CLUSTER_NAMES.get(int(label), f"Cluster {label}") for label in labels
    ]
    return result

# ---------------- TABS ----------------
manual_tab, csv_tab, info_tab = st.tabs(
    ["Enter One Player", "Upload New Players CSV", "About the Clusters"]
)

# ---------------- MANUAL INPUT ----------------
with manual_tab:
    st.subheader("Enter new player attributes")
    st.info(
        "Enter the player's values for the same attributes used to train "
        "the model. Values are not taken from the FIFA dataset automatically."
    )

    with st.form("single_player_form"):
        values = {}
        columns = st.columns(3)

        for index, feature in enumerate(features):
            low = float(minimums.get(feature, 0))
            high = float(maximums.get(feature, 100))
            default = float(medians[feature])

            # Input bounds are based on the training data. Expand slightly
            # so a new player can be entered if values are outside the range.
            if low == high:
                low -= 1
                high += 1

            with columns[index % 3]:
                values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=low,
                    max_value=high,
                    value=min(max(default, low), high),
                    step=1.0,
                    key=f"manual_{feature}"
                )

        submitted = st.form_submit_button(
            "Predict Player Type",
            use_container_width=True
        )

    if submitted:
        try:
            one_player = pd.DataFrame([values], columns=features)
            prediction_result = predict_players(one_player)
            cluster = int(prediction_result.loc[0, "Predicted_Cluster"])
            player_type = prediction_result.loc[0, "Predicted_Player_Type"]

            st.success(f"Predicted cluster: {cluster}")
            st.subheader(player_type)
            st.write(CLUSTER_DESCRIPTIONS.get(cluster, "Player cluster prediction."))
            st.dataframe(prediction_result[["Predicted_Cluster", "Predicted_Player_Type"]])
        except Exception as error:
            st.error(str(error))

# ---------------- CSV UPLOAD ----------------
with csv_tab:
    st.subheader("Predict multiple unseen players")
    st.write(
        "Upload a CSV containing one row per new player. The file must include "
        "all training feature columns with exactly the same column names."
    )

    template = pd.DataFrame([{feature: medians[feature] for feature in features}])
    st.download_button(
        "Download CSV input template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="fifa20_new_players_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Choose a player CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            new_players = pd.read_csv(uploaded_file)
            st.write("Uploaded data preview:")
            st.dataframe(new_players.head())

            if st.button("Predict All Players", use_container_width=True):
                predictions = predict_players(new_players)
                st.success(f"Predictions completed for {len(predictions)} players.")
                st.dataframe(predictions)

                st.download_button(
                    "Download predictions",
                    data=predictions.to_csv(index=False).encode("utf-8"),
                    file_name="fifa20_player_predictions.csv",
                    mime="text/csv"
                )
        except Exception as error:
            st.error(str(error))

# ---------------- CLUSTER INFORMATION ----------------
with info_tab:
    st.subheader("Player cluster descriptions")
    for cluster_id, name in CLUSTER_NAMES.items():
        st.markdown(f"**Cluster {cluster_id}: {name}**")
        st.write(CLUSTER_DESCRIPTIONS[cluster_id])

    st.warning(
        "Cluster numbers are labels, not rankings. The model assigns a group "
        "based on the patterns learned during training."
    )

st.divider()
st.caption("FIFA 20 Player Clustering | K-Means + RobustScaler")
