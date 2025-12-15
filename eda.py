import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set plot style
sns.set(style="whitegrid")

def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print("Data loaded successfully.")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def inspect_data(df):
    print("\n--- Data Info ---")
    print(df.info())
    print("\n--- Data Description ---")
    print(df.describe())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- First 5 Rows ---")
    print(df.head())

def plot_distributions(df, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Numerical columns
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in num_cols:
        plt.figure(figsize=(10, 6))
        sns.histplot(df[col], kde=True)
        plt.title(f'Distribution of {col}')
        plt.savefig(f"{output_dir}/{col}_dist.png")
        plt.close()
    print(f"Distribution plots saved to {output_dir}")

def plot_correlation(df, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    plt.figure(figsize=(12, 10))
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.savefig(f"{output_dir}/correlation_matrix.png")
    plt.close()
    print(f"Correlation matrix saved to {output_dir}")

if __name__ == "__main__":
    data_path = "data/dataset.csv"
    output_dir = "notebooks/eda_plots"
    
    df = load_data(data_path)
    if df is not None:
        inspect_data(df)
        plot_distributions(df, output_dir)
        plot_correlation(df, output_dir)
