"""
Streamlit Dashboard Module

This module provides a Streamlit interface to test new content and predict engagement.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os


@st.cache_data
def load_model_and_preprocessor():
    """
    Load the trained model and preprocessing components.
    """
    try:
        # Try to load saved model first
        if os.path.exists('model/trained_model.pkl'):
            model_data = joblib.load('model/trained_model.pkl')
            return model_data['model'], model_data['scaler'], model_data['label_encoders'], model_data['feature_columns']
        else:
            # Train a new model if saved model doesn't exist
            return train_new_model()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return train_new_model()


def train_new_model():
    """
    Train a new model if saved model is not available.
    """
    try:
        # Load and preprocess data
        df = pd.read_csv('data/content_data.csv')
        df_processed = preprocess_data(df)
        
        # Define features and target
        X = df_processed.drop('EngagementScore', axis=1)
        y = df_processed['EngagementScore']
        
        # Split the dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        return model, None, {}, X.columns.tolist()
    except Exception as e:
        st.error(f"Error training model: {e}")
        return None, None, {}, []


def preprocess_data(df):
    """
    Clean and preprocess the data for model training.
    """
    data = df.copy()
    data = data.drop('Title', axis=1)
    
    # Fill missing values
    data['LengthSeconds'] = data.groupby('Format')['LengthSeconds'].transform(
        lambda x: x.fillna(x.median()) if not x.isna().all() else x.fillna(0)
    )
    data['WordCount'] = data.groupby('Format')['WordCount'].transform(
        lambda x: x.fillna(x.median()) if not x.isna().all() else x.fillna(0)
    )
    data = data.fillna(0)
    
    # Convert categorical variables using one-hot encoding
    data = pd.get_dummies(data, columns=['Format', 'Topic'], prefix=['Format', 'Topic'])
    
    return data


def preprocess_inputs(format_type, topic, readability, sentiment, has_cta, word_count, length_seconds):
    """
    Preprocess user inputs to match training data format.
    """
    # Create a dictionary with the input values
    input_data = {
        'Format': format_type,
        'Topic': topic,
        'ReadabilityScore': readability,
        'SentimentScore': sentiment,
        'HasCTA': 1 if has_cta else 0,
        'WordCount': word_count,
        'LengthSeconds': length_seconds
    }
    
    # Create DataFrame
    df_input = pd.DataFrame([input_data])
    
    # Handle missing values based on format
    if format_type in ['Article', 'Infographic'] and word_count == 0:
        df_input['WordCount'] = 1000  # Default for text formats
    elif format_type in ['Video', 'Poster'] and word_count == 0:
        df_input['WordCount'] = 0  # No words for non-text formats
    
    if format_type in ['Video', 'Poster'] and length_seconds == 0:
        if format_type == 'Video':
            df_input['LengthSeconds'] = 180  # Default video length
        else:
            df_input['LengthSeconds'] = 30   # Default poster length
    elif format_type in ['Article', 'Infographic'] and length_seconds == 0:
        df_input['LengthSeconds'] = 0  # No length for text formats
    
    # Apply one-hot encoding
    df_processed = pd.get_dummies(df_input, columns=['Format', 'Topic'], prefix=['Format', 'Topic'])
    
    return df_processed


def get_shap_explanation(model, input_data, feature_names):
    """
    Get SHAP explanation for the prediction.
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)
        
        # Create feature importance DataFrame
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_values[0]
        }).sort_values('shap_value', key=abs, ascending=False)
        
        return feature_importance
    except Exception as e:
        st.warning(f"Could not generate SHAP explanation: {e}")
        return None


def main():
    """
    Main Streamlit application for content engagement prediction.
    """
    # Page configuration
    st.set_page_config(
        page_title="Content Engagement Predictor",
        page_icon="📊",
        layout="wide"
    )
    
    # Title and description
    st.title("📊 Content Engagement Predictor")
    st.markdown("""
    ### Predict how engaging your content will be!
    
    This app uses machine learning to predict content engagement scores based on various content features.
    Adjust the parameters in the sidebar to see how they affect engagement predictions.
    """)
    
    # Load model
    with st.spinner("Loading model..."):
        model, scaler, label_encoders, feature_columns = load_model_and_preprocessor()
    
    if model is None:
        st.error("Could not load or train the model. Please check your data files.")
        return
    
    # Sidebar for input parameters
    st.sidebar.header("📝 Content Parameters")
    
    # Format selection
    format_type = st.sidebar.selectbox(
        "Content Format",
        ['Article', 'Infographic', 'Video', 'Poster'],
        help="Choose the format of your content"
    )
    
    # Topic selection
    topic = st.sidebar.selectbox(
        "Content Topic",
        ['Nutrition', 'Mental Health', 'Physical Activity', 'Parenting', 'Screen Time'],
        help="Select the main topic of your content"
    )
    
    # Readability score
    readability = st.sidebar.slider(
        "Readability Score",
        min_value=30.0,
        max_value=100.0,
        value=60.0,
        step=0.1,
        help="How readable is your content? (30 = difficult, 100 = very easy)"
    )
    
    # Sentiment score
    sentiment = st.sidebar.slider(
        "Sentiment Score",
        min_value=-1.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        help="Content sentiment (-1 = very negative, 1 = very positive)"
    )
    
    # Has CTA
    has_cta = st.sidebar.checkbox(
        "Has Call-to-Action",
        value=False,
        help="Does your content include a call-to-action?"
    )
    
    # Word count
    word_count = st.sidebar.slider(
        "Word Count",
        min_value=0,
        max_value=2000,
        value=1000,
        step=10,
        help="Number of words in your content (0 for non-text formats)"
    )
    
    # Length in seconds
    length_seconds = st.sidebar.slider(
        "Length (seconds)",
        min_value=0,
        max_value=300,
        value=60,
        step=1,
        help="Content length in seconds (0 for text formats)"
    )
    
    # Add some helpful tips
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 Tips for Higher Engagement")
    st.sidebar.markdown("""
    - **Videos** typically get higher engagement
    - **Parenting** and **Mental Health** topics perform well
    - **Positive sentiment** boosts engagement
    - **Call-to-actions** increase engagement
    - **Readable content** (60-80 score) works best
    """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🎯 Prediction Results")
        
        # Preprocess inputs
        input_data = preprocess_inputs(
            format_type, topic, readability, sentiment, 
            has_cta, word_count, length_seconds
        )
        
        # Make prediction
        if st.button("🔮 Predict Engagement Score", type="primary"):
            try:
                # Ensure input data has all required features
                for feature in feature_columns:
                    if feature not in input_data.columns:
                        input_data[feature] = 0
                
                # Reorder columns to match training data
                input_data = input_data[feature_columns]
                
                # Make prediction
                prediction = model.predict(input_data)[0]
                
                # Display prediction prominently
                st.markdown("### 📈 Predicted Engagement Score")
                
                # Color code the prediction
                if prediction >= 80:
                    color = "green"
                    emoji = "🔥"
                elif prediction >= 60:
                    color = "orange"
                    emoji = "👍"
                else:
                    color = "red"
                    emoji = "📉"
                
                st.markdown(f"""
                <div style="text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px;">
                    <h1 style="color: {color}; font-size: 3em; margin: 0;">{emoji}</h1>
                    <h2 style="color: {color}; margin: 10px 0;">{prediction:.1f}</h2>
                    <p style="margin: 0; color: #666;">out of 100</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Interpretation
                if prediction >= 80:
                    st.success("🎉 Excellent! This content is predicted to have very high engagement.")
                elif prediction >= 60:
                    st.info("✅ Good! This content should perform well.")
                else:
                    st.warning("⚠️ Consider optimizing your content for better engagement.")
                
            except Exception as e:
                st.error(f"Error making prediction: {e}")
    
    with col2:
        st.header("📊 Feature Impact")
        
        # Show feature contributions if prediction was made
        if 'prediction' in locals():
            try:
                # Get SHAP explanation
                shap_explanation = get_shap_explanation(model, input_data, feature_columns)
                
                if shap_explanation is not None:
                    st.markdown("### Top Contributing Features")
                    
                    # Show top 5 features
                    top_features = shap_explanation.head(5)
                    
                    for _, row in top_features.iterrows():
                        impact = row['shap_value']
                        feature_name = row['feature'].replace('_', ' ').title()
                        
                        if impact > 0:
                            st.success(f"📈 {feature_name}: +{impact:.2f}")
                        else:
                            st.error(f"📉 {feature_name}: {impact:.2f}")
                
            except Exception as e:
                st.warning("Could not generate feature explanations.")
    
    # Additional insights section
    st.markdown("---")
    st.header("📋 Content Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Format", format_type)
        st.metric("Topic", topic)
    
    with col2:
        st.metric("Readability", f"{readability:.1f}")
        st.metric("Sentiment", f"{sentiment:.2f}")
    
    with col3:
        st.metric("Has CTA", "Yes" if has_cta else "No")
        st.metric("Word Count", f"{word_count:,}")


if __name__ == "__main__":
    main()
