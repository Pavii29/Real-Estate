import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

def load_data(filepath):
    return pd.read_csv(filepath)

def preprocess_data(df):
    # Drop irrelevant columns for price prediction
    # PropertyID, Address, AgentID are likely high cardinality identifiers
    # ListDate might be useful for time series, but for simple regression we might drop or extract year
    # Let's extract Year from ListDate
    df['ListYear'] = pd.to_datetime(df['ListDate']).dt.year
    
    drop_cols = ['PropertyID', 'Address', 'AgentID', 'ListDate', 'ListingStatus'] 
    # ListingStatus might be 'Active' or 'Sold', if we predict price, maybe we keep it? 
    # But usually we predict price based on features. Let's drop it for now or check its values.
    # If it's all the same, drop. If not, maybe encode. 
    # For now, I'll drop it to simplify.
    
    df = df.drop(columns=drop_cols, errors='ignore')
    
    return df

def create_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

if __name__ == "__main__":
    data_path = "data/dataset.csv"
    processed_data_path = "data/processed_dataset.csv"
    model_path = "data/preprocessor.joblib"
    
    df = load_data(data_path)
    df = preprocess_data(df)
    
    # Define features and target
    target = 'ListPrice'
    X = df.drop(columns=[target])
    y = df[target]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'int32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    
    # Create and fit preprocessor
    preprocessor = create_pipeline(numeric_features, categorical_features)
    X_processed = preprocessor.fit_transform(X)
    
    # Save preprocessor
    joblib.dump(preprocessor, model_path)
    print(f"Preprocessor saved to {model_path}")
    
    # Save processed data (optional, or just save X and y)
    # For simplicity in model training, we might just use the preprocessor in the model pipeline
    # But let's save the split data for consistency
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)
    
    print("Data split and saved to data/")
