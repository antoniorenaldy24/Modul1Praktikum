import logging
import pandas as pd
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

def get_diabetes_preprocessor():
    cols_with_missing_0 = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    cols_others = ['Pregnancies', 'DiabetesPedigreeFunction', 'Age']
    imputer = ColumnTransformer(
        transformers=[
            ('impute_zeros', SimpleImputer(missing_values=0, strategy='median'), cols_with_missing_0),
            ('passthrough', 'passthrough', cols_others)
        ],
        remainder='drop'
    )
    return imputer, cols_with_missing_0 + cols_others

def train_and_export() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info("Loading Diabetes dataset...")
    df_diab = pd.read_csv(DATA_DIR / "diabetes.csv")
    X_diab = df_diab.drop(columns=["Outcome"])
    y_diab = df_diab["Outcome"]
    
    preprocessor, diab_cols = get_diabetes_preprocessor()
    X_diab = X_diab[diab_cols]
    
    logger.info("Training Diabetes Decision Tree...")
    diab_dt = Pipeline(steps=[
        ('preprocessing', preprocessor),
        ('scaler', StandardScaler()),
        ('classifier', DecisionTreeClassifier(random_state=42, max_depth=5))
    ])
    diab_dt.fit(X_diab, y_diab)
    joblib.dump(diab_dt, MODELS_DIR / "diabetes_dt.joblib")
    
    logger.info("Training Diabetes Random Forest...")
    diab_rf = Pipeline(steps=[
        ('preprocessing', preprocessor),
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100))
    ])
    diab_rf.fit(X_diab, y_diab)
    joblib.dump(diab_rf, MODELS_DIR / "diabetes_rf.joblib")
    
    logger.info("Loading Heart Disease dataset...")
    df_heart = pd.read_csv(DATA_DIR / "heart_v2(in).csv")
    X_heart = df_heart.drop(columns=["heart disease"])
    y_heart = df_heart["heart disease"]
    
    logger.info("Training Cardiovascular Decision Tree...")
    heart_dt = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('classifier', DecisionTreeClassifier(random_state=42, max_depth=5))
    ])
    heart_dt.fit(X_heart, y_heart)
    joblib.dump(heart_dt, MODELS_DIR / "heart_dt.joblib")
    
    logger.info("Training Cardiovascular Random Forest...")
    heart_rf = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100))
    ])
    heart_rf.fit(X_heart, y_heart)
    joblib.dump(heart_rf, MODELS_DIR / "heart_rf.joblib")
    
    logger.info("All 4 models trained and exported successfully.")

if __name__ == '__main__':
    train_and_export()
