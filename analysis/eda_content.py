"""
Exploratory Data Analysis Module

This module performs EDA and feature importance analysis on content engagement data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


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


def create_bar_plots(df):
    """
    Create bar plots of average EngagementScore by Format, Topic, and HasCTA.
    
    Args:
        df (pandas.DataFrame): Dataset with engagement data
    """
    print("Creating bar plots...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. Average EngagementScore by Format
    format_engagement = df.groupby('Format')['EngagementScore'].mean().sort_values(ascending=False)
    axes[0].bar(format_engagement.index, format_engagement.values, color='skyblue', alpha=0.7)
    axes[0].set_title('Average Engagement Score by Format', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Format', fontsize=12)
    axes[0].set_ylabel('Average Engagement Score', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for i, v in enumerate(format_engagement.values):
        axes[0].text(i, v + 1, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Average EngagementScore by Topic
    topic_engagement = df.groupby('Topic')['EngagementScore'].mean().sort_values(ascending=False)
    axes[1].bar(topic_engagement.index, topic_engagement.values, color='lightcoral', alpha=0.7)
    axes[1].set_title('Average Engagement Score by Topic', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Topic', fontsize=12)
    axes[1].set_ylabel('Average Engagement Score', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for i, v in enumerate(topic_engagement.values):
        axes[1].text(i, v + 1, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Average EngagementScore by HasCTA
    cta_engagement = df.groupby('HasCTA')['EngagementScore'].mean()
    cta_labels = ['No CTA', 'Has CTA']
    axes[2].bar(cta_labels, cta_engagement.values, color='lightgreen', alpha=0.7)
    axes[2].set_title('Average Engagement Score by CTA', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Has CTA', fontsize=12)
    axes[2].set_ylabel('Average Engagement Score', fontsize=12)
    
    # Add value labels on bars
    for i, v in enumerate(cta_engagement.values):
        axes[2].text(i, v + 1, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('analysis/engagement_bar_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Bar plots saved to: analysis/engagement_bar_plots.png")


def create_scatter_plots(df):
    """
    Create scatter plots of ReadabilityScore and SentimentScore vs EngagementScore.
    
    Args:
        df (pandas.DataFrame): Dataset with engagement data
    """
    print("Creating scatter plots...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. ReadabilityScore vs EngagementScore
    axes[0].scatter(df['ReadabilityScore'], df['EngagementScore'], 
                   alpha=0.6, color='blue', s=30)
    axes[0].set_title('Readability Score vs Engagement Score', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Readability Score', fontsize=12)
    axes[0].set_ylabel('Engagement Score', fontsize=12)
    
    # Add trend line
    z = np.polyfit(df['ReadabilityScore'], df['EngagementScore'], 1)
    p = np.poly1d(z)
    axes[0].plot(df['ReadabilityScore'], p(df['ReadabilityScore']), 
                "r--", alpha=0.8, linewidth=2)
    
    # Calculate and display correlation
    corr_readability = df['ReadabilityScore'].corr(df['EngagementScore'])
    axes[0].text(0.05, 0.95, f'Correlation: {corr_readability:.3f}', 
                transform=axes[0].transAxes, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. SentimentScore vs EngagementScore
    axes[1].scatter(df['SentimentScore'], df['EngagementScore'], 
                   alpha=0.6, color='red', s=30)
    axes[1].set_title('Sentiment Score vs Engagement Score', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Sentiment Score', fontsize=12)
    axes[1].set_ylabel('Engagement Score', fontsize=12)
    
    # Add trend line
    z = np.polyfit(df['SentimentScore'], df['EngagementScore'], 1)
    p = np.poly1d(z)
    axes[1].plot(df['SentimentScore'], p(df['SentimentScore']), 
                "b--", alpha=0.8, linewidth=2)
    
    # Calculate and display correlation
    corr_sentiment = df['SentimentScore'].corr(df['EngagementScore'])
    axes[1].text(0.05, 0.95, f'Correlation: {corr_sentiment:.3f}', 
                transform=axes[1].transAxes, fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('analysis/engagement_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Scatter plots saved to: analysis/engagement_scatter_plots.png")


def create_shap_plot():
    """
    Load the trained model and create SHAP summary plot.
    """
    print("Creating SHAP summary plot...")
    
    try:
        # Load the data
        df = pd.read_csv('data/content_data.csv')
        df_processed = preprocess_data(df)
        
        # Define features and target
        X = df_processed.drop('EngagementScore', axis=1)
        y = df_processed['EngagementScore']
        
        # Split the dataset (same as training)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train a new model (or load if saved)
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        # Create SHAP summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, feature_names=X.columns, 
                         max_display=10, show=False)
        
        plt.tight_layout()
        plt.savefig('analysis/shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("SHAP summary plot saved to: analysis/shap_summary.png")
        
    except Exception as e:
        print(f"Error creating SHAP plot: {e}")


def perform_eda():
    """
    Perform exploratory data analysis on content engagement data.
    """
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS - CONTENT ENGAGEMENT")
    print("=" * 60)
    
    # Create analysis directory if it doesn't exist
    os.makedirs('analysis', exist_ok=True)
    
    # Load the data
    print("Loading data...")
    df = pd.read_csv('data/content_data.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Basic statistics
    print(f"\nBasic Statistics:")
    print(df.describe())
    
    # Create visualizations
    create_bar_plots(df)
    create_scatter_plots(df)
    create_shap_plot()
    
    print(f"\nEDA completed successfully!")
    print(f"All plots saved in the 'analysis/' directory")


def analyze_feature_importance():
    """
    Analyze and visualize feature importance for content engagement prediction.
    """
    print("Feature importance analysis is included in the SHAP plot.")
    print("Run perform_eda() to generate all visualizations.")


def main():
    """
    Main function to run EDA analysis.
    """
    try:
        perform_eda()
    except FileNotFoundError:
        print("Error: data/content_data.csv not found.")
        print("Please run the data generator first: python utils/content_data_generator.py")
    except Exception as e:
        print(f"Error during EDA: {e}")


if __name__ == "__main__":
    main()
