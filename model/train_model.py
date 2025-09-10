"""
Model Training Module

This module trains a regression model for content engagement prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import shap
import matplotlib.pyplot as plt
import os


def preprocess_data(df):
    """
    Clean and preprocess the data for model training.
    
    Args:
        df (pandas.DataFrame): Raw dataset
        
    Returns:
        pandas.DataFrame: Preprocessed dataset
    """
    # Create a copy to avoid modifying original data
    data = df.copy()
    
    # Drop the Title column
    data = data.drop('Title', axis=1)
    
    # Fill missing values
    # For LengthSeconds: fill with median based on Format
    data['LengthSeconds'] = data.groupby('Format')['LengthSeconds'].transform(
        lambda x: x.fillna(x.median()) if not x.isna().all() else x.fillna(0)
    )
    
    # For WordCount: fill with median based on Format
    data['WordCount'] = data.groupby('Format')['WordCount'].transform(
        lambda x: x.fillna(x.median()) if not x.isna().all() else x.fillna(0)
    )
    
    # Fill any remaining NaN values with 0
    data = data.fillna(0)
    
    # Convert categorical variables using one-hot encoding
    data = pd.get_dummies(data, columns=['Format', 'Topic'], prefix=['Format', 'Topic'])
    
    return data


def perform_shap_analysis(model, X_test, feature_names):
    """
    Perform SHAP analysis on the trained model.
    
    Args:
        model: Trained RandomForest model
        X_test: Test features
        feature_names: List of feature names
    """
    print("Performing SHAP analysis...")
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values for test set
    shap_values = explainer.shap_values(X_test)
    
    # Create SHAP summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                     max_display=10, show=False)
    
    # Create analysis directory if it doesn't exist
    os.makedirs('analysis', exist_ok=True)
    
    # Save the plot
    plt.tight_layout()
    plt.savefig('analysis/shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("SHAP summary plot saved to: analysis/shap_summary.png")
    
    # Print global feature importance from SHAP
    mean_shap_values = np.abs(shap_values).mean(0)
    feature_importance_shap = pd.DataFrame({
        'feature': feature_names,
        'shap_importance': mean_shap_values
    }).sort_values('shap_importance', ascending=False)
    
    print(f"\nSHAP Global Feature Importance (Top 10):")
    for i, (_, row) in enumerate(feature_importance_shap.head(10).iterrows(), 1):
        print(f"{i}. {row['feature']:<25} {row['shap_importance']:.4f}")
    
    return shap_values, explainer


def train_regression_model():
    """
    Train a regression model to predict content engagement.
    
    Returns:
        tuple: (model, X_test, y_test, y_pred)
    """
    # Load the data
    print("Loading data...")
    df = pd.read_csv('data/content_data.csv')
    print(f"Dataset shape: {df.shape}")
    
    # Preprocess the data
    print("Preprocessing data...")
    df_processed = preprocess_data(df)
    print(f"Processed dataset shape: {df_processed.shape}")
    
    # Define features and target
    X = df_processed.drop('EngagementScore', axis=1)
    y = df_processed['EngagementScore']
    
    print(f"Features: {list(X.columns)}")
    print(f"Number of features: {X.shape[1]}")
    
    # Split the dataset
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Train RandomForestRegressor
    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"MAE: {mae:.1f}")
    print(f"R² Score: {r2:.2f}")
    
    # Show feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 10 Features:")
    for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
        print(f"{i}. {row['feature']:<25} {row['importance']:.4f}")
    
    # Perform SHAP analysis
    shap_values, explainer = perform_shap_analysis(model, X_test, X.columns)
    
    return model, X_test, y_test, y_pred, shap_values, explainer


def main():
    """
    Main function to train the regression model.
    """
    print("=" * 50)
    print("CONTENT ENGAGEMENT PREDICTION MODEL")
    print("=" * 50)
    
    try:
        model, X_test, y_test, y_pred, shap_values, explainer = train_regression_model()
        print(f"\nModel training and SHAP analysis completed successfully!")
        
    except FileNotFoundError:
        print("Error: data/content_data.csv not found.")
        print("Please run the data generator first: python utils/content_data_generator.py")
    except Exception as e:
        print(f"Error during model training: {e}")


if __name__ == "__main__":
    main()