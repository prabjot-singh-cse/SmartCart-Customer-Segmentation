# SmartCart – Customer Segmentation

A machine learning project that explores customer purchasing behaviour and groups customers into segments using unsupervised learning. The notebook covers data cleaning, feature engineering, exploratory analysis, dimensionality reduction, clustering, and cluster profiling.

## Project Overview

The goal of SmartCart is to identify groups of customers with similar demographic and purchasing patterns. These segments can help a business better understand its customers and plan more targeted marketing strategies.

## Dataset

The notebook loads a CSV file named `smartcart_customers.csv`.

- Original dataset size in the notebook: **2,240 rows and 22 columns**.
- The `Income` column has 24 missing values, which are filled using the median.
- After feature engineering and filtering, **2,236 customer records** remain.

> The CSV file is not included with this README. Add `smartcart_customers.csv` to the project root (or update the notebook path) before running the notebook. Add the dataset's original source and license here when you publish the dataset.

## Workflow

1. **Load and inspect data** – read the CSV with Pandas and inspect its shape, columns, and missing values.
2. **Handle missing values** – replace missing income values with the median income.
3. **Feature engineering** – create `Age`, `Customer_Tenure_Days`, `Total_Spending`, and `Total_Children`; consolidate education and living-status categories.
4. **Clean the data** – remove identifier, redundant source, and individual spending columns after calculating total spending; filter records with age 90 or above and income of 600,000 or above.
5. **Explore relationships** – use pair plots and a correlation heatmap to inspect numerical features.
6. **Encode and scale** – one-hot encode `Education` and `Living_With`, then standardize the features using `StandardScaler`.
7. **Reduce dimensions** – apply PCA and retain three components for visualization and clustering. These components explain approximately **44.95%** of the variance in the scaled features.
8. **Choose the cluster count** – use the Elbow Method with `KneeLocator`; the notebook identifies **4 clusters**. It also calculates silhouette scores for different values of *k*.
9. **Cluster customers** – implement both K-Means and Agglomerative Clustering with four clusters, then visualize the assignments in 3D PCA space.
10. **Profile the segments** – use the Agglomerative Clustering labels to compare average income, total spending, purchase behaviour, age, and other customer attributes.

## Models and Techniques

- **K-Means Clustering** – partitions customers into four clusters.
- **Agglomerative Clustering** – creates four hierarchical clusters using Ward linkage.
- **Principal Component Analysis (PCA)** – reduces the standardized feature space to three components for visualization and clustering.
- **Elbow Method and Silhouette Score** – used to examine candidate cluster counts.

## Segment Snapshot

The following figures are the mean values from the notebook's Agglomerative Clustering profile. Spending and income are shown in the dataset's original units.

| Cluster | Avg. income | Avg. total spending | Avg. web purchases | Avg. store purchases | Living status in profile |
|---|---:|---:|---:|---:|---|
| 0 | 39,680.58 | 221.96 | 3.15 | 4.14 | Partner |
| 1 | 72,808.45 | 1,236.59 | 5.69 | 8.66 | Partner |
| 2 | 36,960.14 | 165.70 | 2.71 | 3.62 | Alone |
| 3 | 70,722.68 | 1,190.39 | 5.79 | 8.43 | Alone |

These are statistical profiles, not predefined customer labels. The cluster numbers are arbitrary identifiers assigned by the clustering algorithm.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- `kneed`
- Jupyter Notebook

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/SmartCart-Customer-Segmentation.git
cd SmartCart-Customer-Segmentation
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kneed jupyter
```

### 4. Add the dataset

Place `smartcart_customers.csv` in the project root, alongside the notebook.

### 5. Run the notebook

```bash
jupyter notebook smartcart.ipynb
```

Run the notebook cells from top to bottom.

## Repository Structure

```text
SmartCart-Customer-Segmentation/
├── smartcart.ipynb
├── smartcart_customers.csv   # Add the dataset; not included here
├── README.md
└── requirements.txt          # Optional dependency list
```

## Future Improvements

- Compare K-Means and Agglomerative Clustering quantitatively using silhouette scores and other appropriate clustering metrics.
- Investigate feature selection and alternative scaling or dimensionality-reduction approaches.
- Add clearer business-oriented names and recommendations for each segment after validating the segment profiles.
- Save the generated plots and include selected visualizations in this README.
- Document the dataset source, usage terms, and any licensing requirements.

## Note

This is an exploratory, notebook-based machine learning project. The notebook demonstrates customer segmentation; it does not currently provide a deployed web application or real-time prediction API.
