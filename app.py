import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load model and data
@st.cache_resource
def load_model():
    return joblib.load("data/best_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("data/dataset.csv")

model = load_model()
df = load_data()

st.set_page_config(page_title="Real Estate Valuation System", layout="wide")

st.title("AI-Based Real Estate Valuation System")
st.markdown("Predict house prices based on property attributes.")

# Sidebar for inputs
st.sidebar.header("Property Details")

def user_input_features():
    # Get unique values for categorical features from the original dataset
    property_types = df['PropertyType'].unique()
    cities = df['City'].unique()
    localities = df['Locality'].unique()
    
    property_type = st.sidebar.selectbox("Property Type", property_types)
    city = st.sidebar.selectbox("City", cities)
    locality = st.sidebar.selectbox("Locality", localities)
    
    bedrooms = st.sidebar.slider("Bedrooms", int(df['Bedrooms'].min()), int(df['Bedrooms'].max()), int(df['Bedrooms'].mean()))
    bathrooms = st.sidebar.slider("Bathrooms", int(df['Bathrooms'].min()), int(df['Bathrooms'].max()), int(df['Bathrooms'].mean()))
    square_feet = st.sidebar.number_input("Square Feet", int(df['SquareFeet'].min()), int(df['SquareFeet'].max()), int(df['SquareFeet'].mean()))
    list_year = st.sidebar.number_input("Listing Year", 2000, 2030, 2024)
    
    data = {
        'PropertyType': [property_type],
        'City': [city],
        'Locality': [locality],
        'Bedrooms': [bedrooms],
        'Bathrooms': [bathrooms],
        'SquareFeet': [square_feet],
        'ListYear': [list_year]
    }
    return pd.DataFrame(data)

input_df = user_input_features()

# Main panel
st.subheader("Property Attributes")
st.write(input_df)

if st.button("Predict Price"):
    prediction = model.predict(input_df)
    st.subheader("Estimated Price")
    st.success(f"${prediction[0]:,.2f}")

st.markdown("---")

# Visualizations
st.subheader("Market Insights")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Price Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['ListPrice'], kde=True, ax=ax)
    st.pyplot(fig)

with col2:
    st.markdown("### Price vs Square Feet")
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='SquareFeet', y='ListPrice', ax=ax)
    st.pyplot(fig)

st.markdown("### Feature Importance")
# Extract feature importance from the model pipeline
# The pipeline is: preprocessor -> model
# We need to get feature names from preprocessor and importance from model
try:
    if hasattr(model.named_steps['model'], 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
        
        # Get feature names from preprocessor
        preprocessor = model.named_steps['preprocessor']
        
        # Numeric features
        num_features = ['Bedrooms', 'Bathrooms', 'SquareFeet', 'ListYear']
        
        # Categorical features (OneHotEncoded)
        cat_features = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(['PropertyType', 'City', 'Locality'])
        
        feature_names = np.concatenate([num_features, cat_features])
        
        # Create DataFrame
        importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)
        
        fig, ax = plt.subplots()
        sns.barplot(data=importance_df, x='Importance', y='Feature', ax=ax)
        st.pyplot(fig)
    else:
        st.info("Selected model does not support feature importance visualization.")
except Exception as e:
    st.warning(f"Could not plot feature importance: {e}")

