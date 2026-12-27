# Run this cell AFTER Step 12, where robust_scaler, robust_kmeans,
# and selected_df have already been fitted/created.

import joblib

model_bundle = {
    "model": robust_kmeans,
    "scaler": robust_scaler,
    "features": selected_df.columns.tolist(),
    "medians": selected_df.median().to_dict(),
    "min_values": selected_df.min().to_dict(),
    "max_values": selected_df.max().to_dict()
}

joblib.dump(model_bundle, "fifa20_clustering_model.pkl")
print("Saved fifa20_clustering_model.pkl successfully!")
