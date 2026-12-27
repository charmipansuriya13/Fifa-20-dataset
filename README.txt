# FIFA 20 Player Clustering Website

## Files
- `app.py`: Streamlit website for manual and CSV predictions on unseen players.
- `export_model_from_notebook.py`: export-cell code; run it inside your notebook after fitting `robust_scaler` and `robust_kmeans`.
- `requirements.txt`: required Python packages.

## 1. Export your trained model
In your FIFA 20 Jupyter notebook, run the code in `export_model_from_notebook.py` AFTER:
- `selected_df` has been created using your final selected features,
- `robust_scaler` has been fitted on `selected_df`,
- `robust_kmeans` has been fitted on `robust_df`.

The notebook cell creates `fifa20_clustering_model.pkl`. Copy that file into this same folder as `app.py`.

Important: use the same fitted scaler and model that generated your final `robust_labels`. Do not fit a new scaler on the unseen player data.

## 2. Install packages
Open Anaconda Prompt or terminal in this folder and run:

    pip install -r requirements.txt

## 3. Start the website

    streamlit run app.py

## 4. Predict unseen players
### One player
Open **Enter One Player** and enter the player's values for all displayed attributes. Click **Predict Player Type**.

### Multiple players
Open **Upload New Players CSV**. Download the template, fill it with new player values, upload it, and click **Predict All Players**.

The uploaded CSV must contain every feature column used during training, with exactly matching column names. Extra columns are allowed and retained in the output. Missing/invalid values in required feature columns are filled with training-set medians.

## Notes
- The app predicts clusters, not a player's match outcome or overall rating.
- The model expects the same feature definitions and scale as the training dataset.
- Cluster IDs are arbitrary labels; they are not player rankings.
- The model bundle contains the trained K-Means model, fitted RobustScaler, feature order, and training medians.
