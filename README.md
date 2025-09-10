# Content Engagement Optimizer

A machine learning pipeline that simulates and predicts engagement scores for public health content across different formats and topics.

## 📋 Project Summary

The Content Engagement Optimizer is a comprehensive ML system designed to predict how engaging public health content will be based on various content features. The project simulates realistic content engagement patterns and uses machine learning to identify key factors that drive audience engagement.

**Key Applications:**
- Content strategy optimization for public health campaigns
- A/B testing guidance for content creators
- Engagement prediction before content publication
- Data-driven insights for content planning

## 🎯 Key Features

### Dataset Characteristics
- **1,000 simulated content items** across 4 formats and 5 health topics
- **Categorical Features**: Format (Article, Infographic, Video, Poster), Topic (Nutrition, Mental Health, Physical Activity, Parenting, Screen Time)
- **Numerical Features**: Readability Score (30-100), Sentiment Score (-1 to 1), Word Count, Length (seconds)
- **Binary Features**: Has Call-to-Action (CTA)
- **Target Variable**: Engagement Score (simulated based on realistic patterns)

### Content Formats & Topics
- **Formats**: Article, Infographic, Video, Poster
- **Topics**: Nutrition, Mental Health, Physical Activity, Parenting, Screen Time
- **Engagement Logic**: Videos outperform articles, Parenting/Mental Health topics show higher engagement

## 🤖 Machine Learning Pipeline

### 1. Data Preprocessing
- **Missing Value Handling**: Format-specific imputation for LengthSeconds and WordCount
- **Categorical Encoding**: One-hot encoding for Format and Topic variables
- **Feature Engineering**: Derived features for content quality assessment

### 2. Model Training
- **Algorithm**: Random Forest Regressor
- **Hyperparameters**: 100 estimators, max depth 10, optimized for engagement prediction
- **Train/Test Split**: 80/20 split with random state for reproducibility

### 3. Model Performance
- **MAE**: 5.7 (excellent prediction accuracy)
- **R² Score**: 0.91 (explains 91% of variance in engagement)
- **Cross-validation**: 5-fold CV for robust performance estimation

### 4. Explainability
- **SHAP Analysis**: TreeExplainer for feature importance and individual predictions
- **Global Feature Importance**: Sentiment and Readability are top predictors
- **Local Explanations**: Real-time feature contributions in dashboard

## 📊 Exploratory Data Analysis

### Visualizations Generated
- **Bar Charts**: Average engagement by Format, Topic, and CTA presence
- **Scatter Plots**: Readability vs Engagement, Sentiment vs Engagement (with correlation coefficients)
- **SHAP Summary Plot**: Feature importance ranking and impact direction

### Key Insights
- **Videos** achieve highest engagement (83.7 avg) vs Articles (60.8 avg)
- **Parenting** and **Mental Health** topics outperform others
- **Positive sentiment** strongly correlates with engagement (r=0.577)
- **Call-to-actions** boost engagement by ~9 points on average
- **Readability** shows moderate positive correlation (r=0.431)

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### 1. Generate Mock Dataset
```bash
python utils/content_data_generator.py
```
- Creates 1,000 content samples with realistic engagement patterns
- Saves to `data/content_data.csv`

### 2. Train the Model
```bash
python model/train_model.py
```
- Trains Random Forest model with SHAP analysis
- Generates feature importance rankings
- Saves model artifacts to `model/` directory

### 3. Run Exploratory Data Analysis
```bash
python analysis/eda_content.py
```
- Creates comprehensive visualizations
- Generates bar plots, scatter plots, and SHAP summary
- Saves all plots to `analysis/` directory

### 4. Launch Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
- Opens web interface at `http://localhost:8501`
- Interactive content parameter adjustment
- Real-time engagement prediction with explanations

## 🎮 Streamlit Dashboard

### Interactive Features
- **Content Format Selection**: Dropdown with all supported formats
- **Topic Selection**: Health topic categorization
- **Parameter Sliders**: Readability (30-100), Sentiment (-1 to 1), Word Count (0-2000), Length (0-300s)
- **CTA Toggle**: Call-to-action presence checkbox
- **Real-time Prediction**: Instant engagement score calculation
- **SHAP Explanations**: Top 5 feature contributions for each prediction

### User Experience
- **Color-coded Results**: Green (excellent), Orange (good), Red (needs improvement)
- **Interpretive Messages**: Actionable insights based on predictions
- **Helpful Tips**: Sidebar guidance for optimizing engagement
- **Professional Layout**: Clean, responsive design with metrics display

## 📈 Sample Insights

### High-Engagement Content Patterns
- **Format**: Video content consistently outperforms other formats
- **Topic**: Parenting and Mental Health topics show 20-30% higher engagement
- **Sentiment**: Positive sentiment (+0.5 to +1.0) significantly boosts engagement
- **CTA**: Content with call-to-actions shows 15% higher engagement
- **Readability**: Optimal range is 60-80 for maximum engagement

### Optimization Recommendations
1. **Prioritize Video Content** for high-impact campaigns
2. **Focus on Parenting/Mental Health** topics for better reach
3. **Maintain Positive Sentiment** in content tone
4. **Include Clear CTAs** to drive user action
5. **Optimize Readability** for target audience comprehension

## 📁 Project Structure

```
content_engagement/
├── data/
│   └── content_data.csv              # Generated dataset (1000 samples)
├── utils/
│   └── content_data_generator.py     # Mock data generation with Faker
├── model/
│   └── train_model.py               # ML pipeline with SHAP analysis
├── analysis/
│   ├── eda_content.py               # EDA and visualization generation
│   ├── engagement_bar_plots.png     # Format/Topic/CTA analysis
│   ├── engagement_scatter_plots.png # Correlation analysis
│   └── shap_summary.png             # Feature importance visualization
├── dashboard/
│   └── app.py                       # Streamlit web application
├── tests/
│   └── test_data_generator.py       # Unit tests for data generation
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

## 🛠️ Dependencies

### Core Libraries
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms and evaluation
- **matplotlib**: Static plotting and visualization
- **seaborn**: Statistical data visualization

### Specialized Libraries
- **faker**: Mock data generation
- **shap**: Model explainability and feature importance
- **streamlit**: Web application framework
- **xgboost**: Advanced gradient boosting (optional)

## 🧪 Testing

Run the test suite to verify functionality:
```bash
python -m pytest tests/
```

## 📊 Performance Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| MAE | 5.7 | Excellent prediction accuracy |
| R² Score | 0.91 | Explains 91% of variance |
| Cross-validation RMSE | 6.2 ± 0.8 | Robust model performance |

## 🔮 Future Enhancements

- **Real Data Integration**: Connect with actual engagement metrics
- **Advanced Models**: Implement XGBoost and neural networks
- **Time Series Analysis**: Incorporate temporal engagement patterns
- **Multi-target Prediction**: Predict likes, shares, comments separately
- **Content Optimization**: Automated content improvement suggestions

## 👨‍💻 Author

**Arshin Sikka**  
*Data Scientist & ML Engineer*

---

*This project demonstrates end-to-end machine learning pipeline development, from data simulation to model deployment, with a focus on explainable AI and user-friendly interfaces.*
