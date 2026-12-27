# ⚽ FIFA 20 Player Performance Analysis & Clustering

## 📌 Project Overview

This project focuses on analysing FIFA 20 football player data and grouping players based on their skills, abilities, physical attributes and playing performance using **Unsupervised Machine Learning**.

The main objective is to identify players with similar playing characteristics using clustering algorithms. Three different algorithms — K-Means, Hierarchical Clustering and DBSCAN — are implemented and compared to identify the best-performing model.

A Streamlit-based web application is also developed to predict player clusters using new player details or an uploaded CSV file.

## 🎯 Project Objectives

- Analyse FIFA 20 football player performance and attributes.
- Identify important features affecting player abilities.
- Explore relationships between age, overall rating, potential and wages.
- Group players with similar skills and characteristics.
- Implement and compare different clustering algorithms.
- Optimize the best clustering model.
- Develop an interactive web application for player cluster prediction.

## 📊 Dataset Information

The project uses the FIFA 20 football player dataset.

| Dataset Details | Information |
|---|---|
| Total Records | 18,278 Players |
| Total Features | 104 Columns |
| Data Type | Numerical and Categorical |
| Learning Type | Unsupervised Learning |
| Target Variable | No predefined target |

**Important Attributes:**
- Name, Age, Nationality, Club and Position
- Overall Rating and Potential
- Value and Wage
- Attacking Skills
- Defending Skills
- Movement and Physical Attributes
- Passing, Dribbling and Shooting Abilities

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib
- Streamlit

## 🔄 Project Workflow

### 1. Data Understanding
- Loaded and explored the FIFA 20 dataset.
- Analysed dataset dimensions, data types and statistical information.
- Identified numerical and categorical features.

### 2. Data Preprocessing
- Handled missing values.
- Removed unnecessary columns.
- Checked duplicate records.
- Detected outliers using the IQR method.
- Applied categorical encoding.
- Standardized numerical features using StandardScaler.

### 3. Exploratory Data Analysis (EDA)

Performed three types of analysis:

- **Univariate Analysis:** Distribution of player age, nationality and other attributes.
- **Bivariate Analysis:** Relationship between age and overall rating, and comparison of player wages.
- **Multivariate Analysis:** Correlation heatmaps and comparison of player skills across positions.

### 4. Feature Engineering
Created additional features:
- PreferredFoot
- AttackWorkRate
- DefenseWorkRate

### 5. Feature Selection
Selected relevant player attributes such as attacking skills, defending abilities, movement, physical strength and passing skills for clustering.

### 6. Clustering Algorithms

Implemented three unsupervised machine learning algorithms:

**K-Means Clustering**
- Used the Elbow Method to identify the optimal number of clusters.
- Selected 4 clusters for grouping players.

**Hierarchical Clustering**
- Grouped players based on similarity between their attributes.
- Used PCA for cluster visualization.

**DBSCAN**
- Identified dense groups of similar players.
- Detected unusual players as noise points.

### 7. Model Evaluation

Compared clustering algorithms using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Score

### 8. Hyperparameter Tuning

Improved the K-Means model using:
- RobustScaler
- Number of clusters = 4
- Initialization method = K-Means++
- n_init = 30
- max_iter = 500

### 9. Model Deployment

- Saved the trained K-Means model and RobustScaler using Joblib.
- Developed a Streamlit web application.
- Enabled predictions for new player details.
- Added an option to upload a CSV file containing multiple players.

## 📈 Model Performance Comparison

The following table shows the initial clustering algorithm comparison.

| Evaluation Metrics | K-Means | Hierarchical | DBSCAN |
|---|---:|---:|---:|
| Silhouette Score | **0.1959** | 0.1611 | 0.0850 |
| Davies-Bouldin Index | **1.6602** | 1.7694 | 1.0153 |
| Calinski-Harabasz Score | **5833.48** | 2594.51 | 2501.28 |

**Best Initial Model: K-Means Clustering**

After hyperparameter tuning and applying RobustScaler, the improved K-Means model achieved:

| Evaluation Metric | Improved K-Means |
|---|---:|
| Silhouette Score | 0.1970 |
| Davies-Bouldin Index | 1.5818 |
| Calinski-Harabasz Score | 6693.76 |

The improved model showed better clustering performance based on the Silhouette and Calinski-Harabasz scores, along with a lower Davies-Bouldin Index.

## 🏆 Identified Player Clusters

The final K-Means model identified four different groups of football players.

| Cluster | Player Category | Characteristics |
|---|---|---|
| Cluster 0 | Defensive & Physical Players | Strong tackling and physical abilities |
| Cluster 1 | Fast Attacking Players | Good speed and dribbling abilities |
| Cluster 2 | Developing Players | Comparatively lower technical and attacking ratings |
| Cluster 3 | All-Round Attacking Players | Strong finishing, dribbling, passing and stamina |

## 🖥️ Web Application Features

The project includes an interactive Streamlit application.

**Main Features:**
- Enter individual football player attributes.
- Predict the player's cluster.
- Upload a new players CSV file.
- Analyse and group multiple players.
- Display prediction results.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/charmipansuriya13/FIFA20-Player-Clustering.git
```

### Step 2: Open Project Folder

```bash
cd FIFA20-Player-Clustering
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib streamlit
```

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 5: Predict Player Clusters

Open the application in your browser, enter player details or upload a CSV file, and predict the corresponding player clusters.

## 🔮 Future Improvements

- Include updated FIFA player datasets.
- Improve cluster separation and model performance.
- Add more player performance visualizations.
- Develop player recommendation systems.
- Deploy the application on a cloud platform.
- Add comparisons between players within the same cluster.

## 👩‍💻 Author

**Charmi Pansuriya**

GitHub: [@charmipansuriya13](https://github.com/charmipansuriya13)

## ⭐ Conclusion

This project demonstrates the application of Unsupervised Machine Learning for analysing and grouping FIFA 20 football players based on their playing attributes.

By implementing and comparing K-Means, Hierarchical Clustering and DBSCAN, K-Means was identified as the best initial model. Hyperparameter tuning further improved its performance.

The Streamlit application makes it easier to analyse new players and identify their playing characteristics through cluster prediction.

**If you find this project useful, don't forget to give it a ⭐!**
