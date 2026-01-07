"""
FILE: train.py
Project: AI-Driven Pharmacogenomic Dosage Prediction
Objective: Data generation, comparative analysis, and model training using global ethnic data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Configuration
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
np.random.seed(42)

# --- 1. DATA GENERATION & BIOINFORMATICS MODELING ---
n_patients = 2500  # Increased sample size for better representation of all groups

# Primary global ethnic groups defined by pharmacogenomic standards (CPIC)
ethnic_groups = [
    'Caucasian', 
    'African', 
    'East Asian', 
    'South Asian', 
    'Latino/Hispanic'
]

data = {
    'Age': np.random.randint(18, 90, n_patients),
    'Weight_kg': np.random.normal(78, 15, n_patients),
    'Ethnicity': np.random.choice(ethnic_groups, n_patients),
    
    # Genetic Variants: 0=Wild Type, 1=Heterozygous, 2=Homozygous Mutant
    # These represent SNPs in CYP2C9 (*2/*3) and VKORC1 (-1639G>A)
    'CYP2C9_Variant': np.random.choice([0, 1, 2], n_patients, p=[0.65, 0.25, 0.10]),
    'VKORC1_Variant': np.random.choice([0, 1, 2], n_patients, p=[0.45, 0.35, 0.20])
}

df = pd.DataFrame(data)

# Refined Clinical Equation:
# Incorporates Age-related decline, weight impact, and heavy genetic weighting.
df['Target_Dose_mg'] = (32 
                        - 0.12 * df['Age'] 
                        + 0.05 * df['Weight_kg'] 
                        - 7.5 * df['CYP2C9_Variant'] 
                        - 10.5 * df['VKORC1_Variant'] 
                        + np.random.normal(0, 1.5, n_patients))

print("\n--- [OK] Global Genomic Dataset Generated ---")

# --- 2. COMPARATIVE POPULATION ANALYSIS ---

# Figure 1: Genetic Impact Trend
plt.figure()
sns.pointplot(x='VKORC1_Variant', y='Target_Dose_mg', data=df, color='#e74c3c', capsize=.2)
plt.title('Genomic Trend: Dose Reduction vs. VKORC1 Variants', fontsize=14)
plt.xlabel('Genotype (0=Wild Type, 2=Homozygous Mutant)')
plt.ylabel('Maintenance Dose (mg/day)')
plt.savefig('genetic_trend.png')

# Figure 2: Ethnic Disparities
plt.figure()
sns.barplot(x='Ethnicity', y='Target_Dose_mg', data=df, palette='viridis', hue='Ethnicity', legend=False)
plt.title('Dosage Requirements Across Global Populations', fontsize=14)
plt.ylabel('Mean Dose (mg)')
plt.savefig('population_disparity.png')

# --- 3. MACHINE LEARNING IMPLEMENTATION ---

# One-Hot Encoding for categorical Ethnicity data
df_ml = pd.get_dummies(df, columns=['Ethnicity'])
X = df_ml.drop('Target_Dose_mg', axis=1)
y = df_ml['Target_Dose_mg']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model: Random Forest Regressor (Excellent for capturing non-linear gene interactions)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)
print(f"Model Training Complete. R-squared Accuracy: {accuracy:.2f}")

# --- 4. EXPORTING FOR CLINICAL USE ---

joblib.dump(model, 'warfarin_model.pkl')
joblib.dump(X.columns.tolist(), 'model_features.pkl')

# Feature Importance Interpretation
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
plt.figure()
importances.plot(kind='barh', color=plt.cm.viridis(np.linspace(0, 1, len(importances))))
plt.title('Feature Importance: Clinical vs. Genetic Variables', fontsize=14)
plt.xlabel('Importance Score (Relative Weight)')
plt.tight_layout()
plt.savefig('feature_importance.png')

print("--- [SUCCESS] Exported: warfarin_model.pkl & model_features.pkl ---")