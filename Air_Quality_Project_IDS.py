# ==============================
# SEMESTER PROJECT: GLOBAL AIR QUALITY ANALYSIS
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 10})

print("✅ Project started. Loading data...")

# ==============================
# STEP 1: DATA PREPROCESSING & CLEANING
# ==============================

print("\n🔍 STEP 1: DATA PREPROCESSING & CLEANING")
print("-" * 50)


print("📥 Reading raw CSV file line by line to ensure correct parsing...")
file_path = "global_air_quality_data_10000.csv"
data_rows = []
with open(file_path, 'r') as f:
    for line in f:
        parts = [x.strip() for x in line.strip().split(',')]
        if len(parts) == 12:
            data_rows.append(parts)

print(f"✅ Successfully parsed {len(data_rows)} valid rows with 12 columns each.")

columns = ["City", "Country", "Date", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "Wind Speed"]
df = pd.DataFrame(data_rows, columns=columns)
print("✅ DataFrame created with meaningful column names.")

# Convert numeric columns
numeric_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "Wind Speed"]
print("🔧 Converting pollutant and weather columns to numeric (non-numeric values → NaN)...")
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("📅 Parsing 'Date' column to datetime format...")
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Impute missing values with median
print("🛠️ Imputing missing values in numeric columns using MEDIAN (robust to outliers)...")
missing_before = df[numeric_cols].isnull().sum().sum()
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
missing_after = df[numeric_cols].isnull().sum().sum()
print(f"   → Missing values reduced from {missing_before} to {missing_after}.")

# Drop invalid dates
initial_rows = len(df)
df = df.dropna(subset=['Date']).reset_index(drop=True)
final_rows = len(df)
print(f"🗑️ Removed {initial_rows - final_rows} rows with invalid dates. Final dataset: {final_rows} rows.")

# Handle outliers using IQR (capping)
def cap_outliers_iqr(df, cols):
    df_out = df.copy()
    for col in cols:
        Q1 = df_out[col].quantile(0.25)
        Q3 = df_out[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df_out[col] < lower) | (df_out[col] > upper)).sum()
        df_out[col] = np.clip(df_out[col], lower, upper)
        print(f"   → Capped {outliers} outliers in '{col}' using IQR bounds [{lower:.2f}, {upper:.2f}]")
    return df_out

print("🧹 Detecting and capping outliers using IQR method (preserving data size)...")
df = cap_outliers_iqr(df, numeric_cols)
print("✅ Outlier handling completed.")

print("\n📌 Descriptive Statistics (after cleaning):")
print(df[numeric_cols].describe().T.round(2))

# ==============================
# IMPROVED AQI CALCULATION (Using ALL Pollutants)
# ==============================

print("\n🧠 Calculating AQI using EPA-style breakpoints for ALL pollutants (PM2.5, PM10, CO, NO2, SO2, O3)...")

def calculate_aqi(pm25, pm10, co, no2, so2, o3):
    def sub_index(c, breakpoints):
        for (c_low, c_high, i_low, i_high) in breakpoints:
            if c_low <= c <= c_high:
                return ((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low
        return 500.0  

    pm25_bp = [(0, 30, 0, 50), (30.1, 60, 51, 100), (60.1, 90, 101, 150), (90.1, 120, 151, 200), (120.1, 250, 201, 300), (250.1, 500, 301, 500)]
    pm10_bp = [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 150), (251, 350, 151, 200), (351, 420, 201, 300), (421, 600, 301, 500)]
    co_bp = [(0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200), (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)]
    no2_bp = [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 150), (181, 280, 151, 200), (281, 400, 201, 300), (401, 700, 301, 500)]
    so2_bp = [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 150), (381, 800, 151, 200), (801, 1600, 201, 300), (1601, 3200, 301, 500)]
    o3_bp = [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150), (86, 105, 151, 200), (106, 200, 201, 300), (201, 400, 301, 500)]

    aqi_pm25 = sub_index(pm25, pm25_bp)
    aqi_pm10 = sub_index(pm10, pm10_bp)
    aqi_co   = sub_index(co,   co_bp)
    aqi_no2  = sub_index(no2,  no2_bp)
    aqi_so2  = sub_index(so2,  so2_bp)
    aqi_o3   = sub_index(o3,   o3_bp)

    return max(aqi_pm25, aqi_pm10, aqi_co, aqi_no2, aqi_so2, aqi_o3)

df['AQI'] = df.apply(lambda row: calculate_aqi(
    row['PM2.5'], row['PM10'], row['CO'],
    row['NO2'], row['SO2'], row['O3']
), axis=1)

print("✅ AQI computed for all records using the maximum sub-index (standard EPA method).")


print("🏷️ Mapping numerical AQI to categories: Good (≤50), Moderate (≤100), Unhealthy (≤150), Hazardous (>150)...")
def categorize_aqi(aqi):
    if aqi <= 50:
        return 'Good'
    elif aqi <= 100:
        return 'Moderate'
    elif aqi <= 150:
        return 'Unhealthy'
    else:
        return 'Hazardous'

df['AQI_Category'] = df['AQI'].apply(categorize_aqi)
print("📊 AQI category distribution:")
print(df['AQI_Category'].value_counts())

print("📏 Standardizing all numerical features using StandardScaler (mean=0, std=1)...")
features = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "Wind Speed"]
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])
print("✅ Feature scaling completed.")

# Split data
print("🔀 Splitting dataset into 80% training and 20% testing...")
X = df[features]
y_reg = df['PM2.5']          
y_clf = df['AQI_Category']  

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

print(f"✅ Regression split: {X_train_reg.shape[0]} train / {X_test_reg.shape[0]} test")
print(f"✅ Classification split: {X_train_clf.shape[0]} train / {X_test_clf.shape[0]} test (stratified)")

print("✅ STEP 1: Data Preprocessing & Cleaning — COMPLETED.\n")

# ==============================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================

print("🔍 STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("-" * 50)

# Create a clean copy for EDA in original scale
print("🔄 Creating a clean copy of data in original (unscaled) units for meaningful EDA...")
df_clean = pd.DataFrame(data_rows, columns=columns)
for col in numeric_cols:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    df_clean[col].fillna(df_clean[col].median(), inplace=True)
df_clean['Date'] = pd.to_datetime(df_clean['Date'], errors='coerce')
df_clean = df_clean.dropna(subset=['Date']).reset_index(drop=True)
df_clean = cap_outliers_iqr(df_clean, numeric_cols)
df_clean['AQI'] = df_clean.apply(lambda row: calculate_aqi(
    row['PM2.5'], row['PM10'], row['CO'],
    row['NO2'], row['SO2'], row['O3']
), axis=1)
df_clean['AQI_Category'] = df_clean['AQI'].apply(categorize_aqi)

# 2.a: Target distribution
print("📊 2.a: Plotting AQI category distribution...")
plt.figure(figsize=(10, 6))
ax = sns.countplot(data=df_clean, x='AQI_Category', order=df_clean['AQI_Category'].value_counts().index)
plt.title('AQI Category Distribution')
plt.xticks(rotation=15)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom')
plt.tight_layout()
plt.savefig('eda_aqi_distribution.png')
plt.show()

# 2.b: Univariate distributions
print("📊 2.b: Plotting univariate distributions of key pollutants...")
plt.figure(figsize=(15, 10))
for i, col in enumerate(features[:6]):
    plt.subplot(2, 3, i+1)
    sns.histplot(df_clean[col], kde=True, bins=30)
    plt.title(f'{col} Distribution (After Cleaning)')
plt.tight_layout()
plt.savefig('eda_pollutant_distributions.png')
plt.show()

# 2.c: CORRELATION MATRIX FOR POLLUTANTS AND METEOROLOGICAL VARIABLES 
print("📊 2.c: Generating CORRELATION MATRIX matching your reference image...")


all_features = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "Wind Speed"]


corr_matrix = df_clean[all_features].corr()


plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".4f",        
    cmap='RdBu_r',    
    center=0,         
    square=True,      
    linewidths=0.5,   
    cbar_kws={"shrink": .8}
)

plt.title('Pollutant Correlation Matrix', fontsize=14, pad=15)
plt.xticks(rotation=0)  
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_pollutant_correlation_matrix.png', dpi=150)
plt.show()

print("✅ Generated correlation matrix matching your reference image.")

# 2.d: AQI by Country (Top 8)
print("🌍 2.d: Analyzing AQI distribution across top 8 most frequent countries...")
top_countries = df_clean['Country'].value_counts().head(8).index
plt.figure(figsize=(12, 6))
sns.countplot(
    data=df_clean[df_clean['Country'].isin(top_countries)],
    x='Country',
    hue='AQI_Category',
    hue_order=['Good', 'Moderate', 'Unhealthy', 'Hazardous']
)
plt.xticks(rotation=45)
plt.title('AQI Category Distribution by Country (Top 8)')
plt.tight_layout()
plt.savefig('eda_aqi_by_country.png')
plt.show()
print("✅ Country-wise AQI comparison completed.")

print("✅ STEP 2: EDA — COMPLETED.\n")

# ==============================
# STEP 3: MODELING
# ==============================

# ----- REGRESSION (Predict PM2.5) -----
reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "SVR": SVR(kernel='rbf', C=1.0),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

reg_results = {}
print("\n🔄 Training REGRESSION models...")
for name, model in reg_models.items():
    model.fit(X_train_reg, y_train_reg)
    y_pred = model.predict(X_test_reg)
    mae = mean_absolute_error(y_test_reg, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred))
    r2 = r2_score(y_test_reg, y_pred)
    reg_results[name] = {
        "MAE": round(mae, 5),
        "RMSE": round(rmse, 5),
        "R²": round(r2, 5)
    }

reg_df = pd.DataFrame(reg_results).T
print("\n📊 REGRESSION RESULTS:")
print(reg_df.to_string(float_format="%.5f"))

# ----- CLASSIFICATION (Predict AQI Category) -----
clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

clf_results = {}
print("\n🔄 Training CLASSIFICATION models...")
for name, model in clf_models.items():
    model.fit(X_train_clf, y_train_clf)
    y_pred = model.predict(X_test_clf)
    
    
    acc = round(accuracy_score(y_test_clf, y_pred), 4)
    prec_weighted = round(precision_score(y_test_clf, y_pred, average='weighted', zero_division=0), 4)
    rec_weighted = round(recall_score(y_test_clf, y_pred, average='weighted', zero_division=0), 4)
    f1_weighted = round(f1_score(y_test_clf, y_pred, average='weighted', zero_division=0), 4)
    f1_macro = round(f1_score(y_test_clf, y_pred, average='macro', zero_division=0), 4)

    clf_results[name] = {
        "Accuracy": acc,
        "Precision (weighted)": prec_weighted,
        "Recall (weighted)": rec_weighted,
        "F1-Score (weighted)": f1_weighted,
        "F1-Score (macro)": f1_macro
    }
    
    cm = confusion_matrix(y_test_clf, y_pred, labels=['Good', 'Moderate', 'Unhealthy', 'Hazardous'])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Good', 'Moderate', 'Unhealthy', 'Hazardous'],
                yticklabels=['Good', 'Moderate', 'Unhealthy', 'Hazardous'])
    plt.title(f'Confusion Matrix: {name}')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.show()

clf_df = pd.DataFrame(clf_results).T
print("\n📊 CLASSIFICATION RESULTS :")
print(clf_df.to_string(float_format="%.4f"))

# ==============================
# STEP 4: INTERPRETATION
# ==============================

# Feature importance (Random Forest Classifier)
best_clf = RandomForestClassifier(n_estimators=100, random_state=42)
best_clf.fit(X_train_clf, y_train_clf)
importances = best_clf.feature_importances_

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features, palette='viridis')
plt.title('Feature Importance for AQI Prediction')
plt.xlabel('Importance')
plt.show()

# Best models
best_reg = reg_df['R²'].idxmax()
best_clf_name = clf_df['F1-Score (weighted)'].idxmax()

print(f"\n🏆 Best Regression Model: {best_reg} (R² = {reg_df.loc[best_reg, 'R²']:.5f})")
print(f"🏆 Best Classification Model: {best_clf_name} (F1-weighted = {clf_df.loc[best_clf_name, 'F1-Score (weighted)']:.4f})")

print("\n✅ Project completed successfully!")