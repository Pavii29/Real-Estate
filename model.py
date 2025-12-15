import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

def load_data():
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_train = pd.read_csv("data/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"--- {model_name} ---")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R²: {r2:.4f}")
    return r2

def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_data()
    preprocessor = joblib.load("data/preprocessor.joblib")
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, random_state=42)
    }
    
    best_score = -float('inf')
    best_model = None
    best_model_name = ""
    
    results = {}
    
    for name, model in models.items():
        # Create a pipeline with preprocessor and model
        # Note: Preprocessor was already fit on X_train during preprocessing step? 
        # Wait, in preprocessing.py I did fit_transform on X and saved the preprocessor.
        # But here I loaded X_train/X_test which are raw features (except dropped cols).
        # So I need to use the preprocessor in the pipeline.
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        pipeline.fit(X_train, y_train)
        score = evaluate_model(pipeline, X_test, y_test, name)
        results[name] = score
        
        if score > best_score:
            best_score = score
            best_model = pipeline
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with R²: {best_score:.4f}")
    
    # Save best model
    joblib.dump(best_model, "data/best_model.joblib")
    print("Best model saved to data/best_model.joblib")

if __name__ == "__main__":
    train_and_evaluate()
