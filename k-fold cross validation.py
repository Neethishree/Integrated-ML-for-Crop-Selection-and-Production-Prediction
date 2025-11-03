import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error, classification_report, confusion_matrix

# --- Configuration ---
SAMPLE_SIZE = 75000 
sns.set_style("whitegrid")
RANDOM_STATE = 42
N_SPLITS = 5

# --- 1. Data Loading --- 
try:
    # --- UPDATE THESE FILE PATHS TO YOUR LOCAL LOCATIONS ---
    # NOTE: These paths are placeholders based on the provided notebook's error output.
    rec_df = pd.read_csv(r"C:\Users\neeth\Downloads\Crop_recommendation.csv")
    yield_df = pd.read_csv(r"C:\Users\neeth\Downloads\crop_yield.csv")
    print("✅ Datasets Loaded Successfully")
except FileNotFoundError:
    print("❌ Error: Dataset files not found. Please check file paths.")
    exit()

print("Crop Recommendation Columns:", rec_df.columns.tolist())
print("Crop Yield Columns:", yield_df.columns.tolist())

# --- 2. Cleaning & Normalization ---
rec_df.columns = rec_df.columns.str.lower().str.strip().str.replace(' ', '_')
yield_df.columns = yield_df.columns.str.lower().str.strip().str.replace(' ', '_')

# Standardize column names
rec_df.rename(columns={'label': 'crop', 'water_availability': 'rainfall'}, inplace=True)

# Clean crop names
rec_df['crop'] = rec_df['crop'].str.strip().str.lower()
yield_df['crop'] = yield_df['crop'].str.strip().str.lower()

# --- 3. Crop Name Mapping (Unification) ---
crop_mapping = {
    'arhar/tur': 'pigeonpeas',
    'gram': 'chickpea',
    'cotton(lint)': 'cotton',
    'other\xa0rabi pulses': 'lentil',
    'other rabi pulses': 'lentil',
}
yield_df['crop'] = yield_df['crop'].replace(crop_mapping)

# --- 4. Merge Datasets ---
merged_df = pd.merge(rec_df, yield_df, on='crop', how='inner')
merged_df = merged_df.drop_duplicates().ffill()

print(f"\n✅ Merge successful — merged_df shape: {merged_df.shape}")
print("Unique crops after merge:", merged_df['crop'].unique())

# --- 5. Encode categorical variables ---
le_crop = LabelEncoder()
merged_df['crop_encoded'] = le_crop.fit_transform(merged_df['crop'])

# Encode season/state
for col in ['season_x', 'season_y', 'state']:
    if col in merged_df.columns:
        merged_df[col] = LabelEncoder().fit_transform(merged_df[col].astype(str))

# --- Corrected Data Subsampling ---
if len(merged_df) > SAMPLE_SIZE:
    X_full = merged_df.drop('crop', axis=1)
    y_full_crop = merged_df['crop']

    # Sample the data while maintaining class balance (stratify=y_full_crop)
    X_sampled, _, y_sampled_crop, _ = train_test_split(
        X_full, 
        y_full_crop, 
        train_size=SAMPLE_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y_full_crop
    )
    print(f"Sampling full data to {SAMPLE_SIZE} rows.")
else:
    X_sampled = merged_df.drop('crop', axis=1)
    y_sampled_crop = merged_df['crop']

# --- 6. Stage 1: Crop Recommendation (Classification) - Cross-Validation ---
print("\n--- STAGE 1: Crop Recommendation (Classification) ---")

class_features = ['temperature', 'humidity', 'ph', 'rainfall'] 

X_class = X_sampled[class_features]
y_class = y_sampled_crop

# 1. Define the CV strategy (Stratified KFold is crucial for classification)
cv_strategy_class = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# 2. Initialize the model
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

# 3. Perform Cross-Validation for Accuracy (n_splits argument removed)
class_scores = cross_val_score(
    rf_classifier, 
    X_class, 
    y_class, 
    cv=cv_strategy_class, 
    scoring='accuracy', 
    n_jobs=-1
)

# 4. Report Cross-Validated Results
print(f"🌱 Cross-Validated Accuracy ({N_SPLITS}-Fold): {class_scores.mean():.4f} ± {class_scores.std():.4f}")

# 5. Train the final classifier model on the full sampled dataset for the demo
rf_classifier.fit(X_class, y_class)

# --- 7. Stage 2: Yield Prediction (Regression) - Cross-Validation ---
print("\n--- STAGE 2: Yield Prediction (Regression) ---")

reg_target = 'yield'
# Features for regression include all available encoded and numeric data, excluding the target itself.
reg_features = [col for col in X_sampled.columns if col not in [reg_target]]

if reg_target not in X_sampled.columns:
    print(f"❌ '{reg_target}' column not found in dataset. Please check CSV structure.")
    exit()

X_reg = X_sampled.drop(reg_target, axis=1)
y_reg = X_sampled[reg_target]

# Standardize numeric features (using all relevant features for regression X_reg)
scaler = StandardScaler()
X_reg_scaled = scaler.fit_transform(X_reg)

# 1. Define the CV strategy (Standard KFold for regression)
cv_strategy_reg = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# 2. Initialize the model
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

# 3. Perform Cross-Validation for R² and RMSE (n_splits argument removed)
r2_scores = cross_val_score(
    rf_regressor, 
    X_reg_scaled, 
    y_reg, 
    cv=cv_strategy_reg, 
    scoring='r2', 
    n_jobs=-1
)

neg_mse_scores = cross_val_score(
    rf_regressor, 
    X_reg_scaled, 
    y_reg, 
    cv=cv_strategy_reg, 
    scoring='neg_mean_squared_error', 
    n_jobs=-1
)

# 4. Calculate RMSE from negative MSE scores
rmse_scores = np.sqrt(-neg_mse_scores)

# 5. Report Cross-Validated Results
print(f"🌾 Cross-Validated R² ({N_SPLITS}-Fold): {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")
print(f"🌾 Cross-Validated RMSE ({N_SPLITS}-Fold): {rmse_scores.mean():.4f} ± {rmse_scores.std():.4f}")

# 6. Train the final regressor model on the full scaled dataset for the demo/deployment
rf_regressor.fit(X_reg_scaled, y_reg)

# --- 8. Feature Importance (Using the final trained regressor) ---
importances = pd.Series(
    rf_regressor.feature_importances_, 
    index=X_reg.columns
).sort_values(ascending=False)

print("\nTop 5 Important Features for Yield Prediction:")
print(importances.head(5))

# --- 9. Integrated System Demo (Using the final CV-trained models) --- 
print("\n🔍 Integrated System Demo")

# Use a random sample from the original feature set for a realistic demo input
demo_index = np.random.randint(0, len(X_class))

# 1. Recommendation (Classification Stage)
sample_class_input = X_class.iloc[[demo_index]]
predicted_crop = rf_classifier.predict(sample_class_input)[0]

# 2. Yield Prediction (Regression Stage)
sample_reg_input = X_reg.iloc[[demo_index]]

# Standardize the input using the fitted scaler
sample_reg_scaled = scaler.transform(sample_reg_input)
predicted_yield = rf_regressor.predict(sample_reg_scaled)[0]

print(f"Simulated Input from Row {demo_index}:")
print(sample_class_input.to_string(index=False))
print(f"\nPredicted Crop: {predicted_crop.capitalize()}")
print(f"Predicted Yield: {predicted_yield:.2f} (Units of Yield)")

# --- 10. Optional: Visualization Setup (Using a separate single split for plotting metrics) ---

# Prepare data for visual evaluation (e.g., 80/20 split)
X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class, y_class, test_size=0.2, random_state=RANDOM_STATE, stratify=y_class
)
# Re-scale X_reg data for plotting split
X_reg_plot_full = X_reg.copy()
X_reg_scaled_plot = scaler.fit_transform(X_reg_plot_full)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg_scaled_plot, y_reg, test_size=0.2, random_state=RANDOM_STATE
)

# Re-train models on the split data for plotting
rf_classifier_plot = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_classifier_plot.fit(X_train_class, y_train_class)

rf_regressor_plot = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_regressor_plot.fit(X_train_reg, y_train_reg)

y_pred_class_plot = rf_classifier_plot.predict(X_test_class)
y_pred_reg_plot = rf_regressor_plot.predict(X_test_reg)
r2_plot = r2_score(y_test_reg, y_pred_reg_plot)

# --- 11. Confusion Matrix (Stage 1) ---
print("\n📋 Classification Report (Visual Test Split)\n")
print(classification_report(y_test_class, y_pred_class_plot))

cm = confusion_matrix(y_test_class, y_pred_class_plot)
crop_labels = sorted(y_test_class.unique())

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues', 
    xticklabels=crop_labels, 
    yticklabels=crop_labels
)
plt.title('Confusion Matrix for Crop Recommendation (Visual Test Split)')
plt.xlabel('Predicted Crop')
plt.ylabel('True Crop')
plt.tight_layout()
plt.show()

# --- 12. Feature Importance Plot (Stage 2) ---
plt.figure(figsize=(10, 6))
sns.barplot(x=importances.head(10).values, y=importances.head(10).index, palette="viridis")
plt.title('Top 10 Feature Importance for Yield Prediction (Random Forest)')
plt.xlabel('Feature Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

# --- 13. Yield Prediction Scatter Plot (Stage 2) ---
plt.figure(figsize=(8, 8))
plt.scatter(y_test_reg, y_pred_reg_plot, alpha=0.5, color='green')
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=3)
plt.xlabel('Actual Yield (Test Data)')
plt.ylabel('Predicted Yield')
plt.title(f'Actual vs. Predicted Yield (R² = {r2_plot:.4f})')
plt.axis('equal')
plt.tight_layout()
plt.show()
