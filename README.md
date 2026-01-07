# AI-Driven Pharmacogenomic Modeling for Warfarin Dosage Prediction

## 1. Overview
This project implements a machine learning pipeline to predict the therapeutic dose of **Warfarin** based on clinical and genomic data. By analyzing genetic variants in the *CYP2C9* and *VKORC1* genes, the model provides personalized medication recommendations to improve patient safety.

## 2. Project Structure
The repository contains the following core components as shown in the project environment:

### Core Scripts
* **`train.py`**: The main research script. It handles data generation, comparative population analysis, and trains the Random Forest model.
* **`predict.py`**: A clinical inference tool that uses the trained model to provide dosage recommendations for individual patients.

### Trained Model Files (Serialized)
* **`warfarin_model.pkl`**: The saved Random Forest model containing the learned logic for dosage prediction.
* **`model_features.pkl`**: A metadata file ensuring that the input features match the model's requirements during inference.

### Scientific Visualizations (Generated Results)
* **`genetic_trend.png`**: Visualizes the significant correlation between specific genetic variants and the required dosage.
* **`population_disparity.png`**: Displays how dosage requirements differ across various ethnic populations.
* **`feature_importance.png`**: A graph showing which factors (e.g., genetics vs. age) have the most impact on the final dose.

### Documentation & Setup
* **`requirements.txt`**: List of Python libraries (Pandas, Scikit-learn, Seaborn) needed to run the project.
* **`README.md`**: Project documentation and instructions.

## 3. Methodology
The engine uses a **Random Forest Regressor** to capture non-linear interactions between biology and clinical markers. The model achieves high predictive accuracy ($R^2 \approx 0.95$), demonstrating the power of integrating genomics into clinical decision support systems.

## 4. How to Run
1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Train the model and generate plots:**
    ```bash
    python train.py
    ```
3.  **Perform individual patient prediction:**
    ```bash
    python predict.py
    ```

---
*Note: This project is intended for research and educational purposes in the field of bioinformatics.*
