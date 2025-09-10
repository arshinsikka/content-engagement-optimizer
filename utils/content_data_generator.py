"""
Content Data Generator Module

This module generates mock data for content engagement analysis.
"""

import pandas as pd
import numpy as np
from faker import Faker
import random


def generate_engagement_score(format_type, topic, readability_score, sentiment_score, has_cta):
    """
    Generate engagement score based on content features.
    
    Args:
        format_type (str): Content format
        topic (str): Content topic
        readability_score (float): Readability score (30-90)
        sentiment_score (float): Sentiment score (-1 to 1)
        has_cta (int): Has call-to-action (0 or 1)
    
    Returns:
        float: Engagement score
    """
    # Base engagement score
    base_score = 50
    
    # Format multipliers (Videos get more engagement)
    format_multipliers = {
        'Video': 1.4,
        'Article': 1.0,
        'Infographic': 1.2,
        'Poster': 0.8
    }
    
    # Topic multipliers (Parenting and Mental Health are higher engaging)
    topic_multipliers = {
        'Parenting': 1.3,
        'Mental Health': 1.25,
        'Nutrition': 1.1,
        'Physical Activity': 1.0,
        'Screen Time': 0.9
    }
    
    # Calculate engagement score
    score = base_score
    score *= format_multipliers.get(format_type, 1.0)
    score *= topic_multipliers.get(topic, 1.0)
    
    # Add readability influence (higher is better)
    score += (readability_score - 60) * 0.5
    
    # Add sentiment influence (positive sentiment boosts engagement)
    score += sentiment_score * 20
    
    # Add CTA bonus
    if has_cta:
        score += 10
    
    # Add some random noise
    score += random.uniform(-5, 5)
    
    return max(0, score)


def generate_mock_data(n_samples=1000):
    """
    Generate mock content engagement data.
    
    Args:
        n_samples (int): Number of content items to generate
    
    Returns:
        pandas.DataFrame: Mock dataset with content features and engagement metrics
    """
    fake = Faker()
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    formats = ['Article', 'Infographic', 'Video', 'Poster']
    topics = ['Nutrition', 'Mental Health', 'Physical Activity', 'Parenting', 'Screen Time']
    
    data = []
    
    for i in range(n_samples):
        # Generate basic content info
        title = fake.sentence(nb_words=random.randint(3, 8)).rstrip('.')
        format_type = random.choice(formats)
        topic = random.choice(topics)
        
        # Generate LengthSeconds based on format
        if format_type == 'Video':
            length_seconds = random.randint(60, 300)
        elif format_type == 'Poster':
            length_seconds = random.randint(10, 60)
        else:  # Article, Infographic
            length_seconds = np.nan
        
        # Generate WordCount for text formats
        if format_type in ['Article', 'Infographic']:
            word_count = random.randint(200, 2000)
        else:
            word_count = np.nan
        
        # Generate other features
        readability_score = random.uniform(30, 90)
        sentiment_score = random.uniform(-1, 1)
        has_cta = random.choice([0, 1])
        
        # Generate engagement score
        engagement_score = generate_engagement_score(
            format_type, topic, readability_score, sentiment_score, has_cta
        )
        
        data.append({
            'Title': title,
            'Format': format_type,
            'Topic': topic,
            'LengthSeconds': length_seconds,
            'WordCount': word_count,
            'ReadabilityScore': round(readability_score, 2),
            'SentimentScore': round(sentiment_score, 3),
            'HasCTA': has_cta,
            'EngagementScore': round(engagement_score, 2)
        })
    
    return pd.DataFrame(data)


def main():
    """
    Main function to generate and save mock dataset.
    """
    print("Generating mock content engagement dataset...")
    
    # Generate the dataset
    df = generate_mock_data(1000)
    
    # Save to CSV
    df.to_csv('data/content_data.csv', index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nDataset saved to: data/content_data.csv")


if __name__ == "__main__":
    main()