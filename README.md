# Ames House Price Predictor

An instant property valuation app that predicts house listing prices using a leak-free Scikit-learn **Ridge Regression** pipeline trained on the Ames Housing dataset (`1,460` rows, `81` columns). Deployed as an interactive **Streamlit** web app using 12 key price-driving features.

---

## Methodology

### 1. Exploratory Data Analysis & Target Variable
* **Dataset Shape:** `1,460` rows × `81` columns, with missing values across `19` features.
* **Target (`SalePrice`):** Right-skewed distribution, with most homes priced between **$100,000** and **$200,000**.
  * Min: `$34,900` | Max: `$755,000`
  * Mean: `$180,921` | Median: `$163,000`
* Applied a **log transformation** (`np.log`) to `SalePrice` during training to normalize skewness and stabilize prediction errors across mid-range homes, then converted predictions back to dollars with `np.expm1`.

### 2. Outlier Detection & Train-Test Split
* Identified the top 10 features most correlated with `SalePrice` (`OverallQual`: `0.79`, `GrLivArea`: `0.71`, `GarageCars`: `0.64`, `GarageArea`: `0.62`, `TotalBsmtSF`: `0.61`, `1stFlrSF`: `0.61`, `FullBath`: `0.56`, `TotRmsAbvGrd`: `0.53`, `YearBuilt`: `0.52`, `YearRemodAdd`: `0.51`).
* Plotted each against `SalePrice` using scatter plots and spotted **2 extreme outliers** (`GrLivArea > 4000` with `SalePrice < 300,000`).
* Performed an **80/20 train-test split** first, then removed those 2 outliers strictly from `X_train` and `y_train` to prevent data leakage.

### 3. Handling Missing Values
Grouped missing features based on whether absence meant the feature doesn't exist or the data was truly missing (fit on `X_train`, applied to `X_test`):
* **Structural categorical (`"None"`):** `Alley`, `MasVnrType`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `PoolQC`, `Fence`, `MiscFeature`
* **Structural numerical (`0`):** `MasVnrArea`, `GarageYrBlt`
* **Truly missing:** `LotFrontage` (filled with **median**), `Electrical` (filled with **mode**)

### 4. Multicollinearity Removal (6 Columns Dropped)
* **Numerical Correlation (`> 0.8`):**
  * `TotalBsmtSF` vs `1stFlrSF` → dropped `1stFlrSF`
  * `GrLivArea` vs `TotRmsAbvGrd` → dropped `TotRmsAbvGrd`
  * `YearBuilt` vs `GarageYrBlt` → dropped `GarageYrBlt`
  * `GarageCars` vs `GarageArea` → dropped `GarageArea`
* **VIF Check:** Verified remaining numeric features (excluding `TotalBsmtSF` and `GrLivArea`); no feature had a VIF greater than `5`.
* **Categorical Association (Cramér's V `> 0.7`):** Dropped `Exterior2nd` and `GarageQual`.

### 5. Feature Selection (Top 12 Features)
Used **permutation importance** with a `RandomForestRegressor` to select the top 12 features for a fast, user-friendly input form:

`OverallQual` • `GrLivArea` • `TotalBsmtSF` • `GarageCars` • `YearBuilt` • `LotArea` • `GarageType` • `YearRemodAdd` • `OverallCond` • `CentralAir` • `Neighborhood` • `BsmtFinSF1`

### 6. Preprocessing & Modeling
* **Preprocessing Pipeline (`ColumnTransformer`):** `StandardScaler` for numerical features and `OneHotEncoder(handle_unknown='ignore')` for categorical features—fit on `X_train` and applied to `X_test`.
* **Models Compared (5-fold CV):**
  * **Ridge Regression** (`GridSearchCV`) — **Best model** (lowest RMSE)
  * Lasso Regression (`GridSearchCV`)
  * Random Forest (`RandomizedSearchCV`)
  * XGBoost (`RandomizedSearchCV`)

### 7. Deployment
* Bundled the fitted preprocessor and winning Ridge model into a single Scikit-learn `Pipeline` and serialized it with **`joblib`** (`house_price_model.joblib`).
* Built an interactive UI with **Streamlit** (`app.py`) and deployed it to **Streamlit Community Cloud**.
