# Tenant Screening & Retention Predictor

A Streamlit web application that helps property managers make decisions about potential tenants using machine learning to predict whether they're a suitable tenant.

## What It Does

This application analyzes tenant information to:

- **Screen Tenants**: Uses machine learning to recommend approval, rejection, or conditional approval based on financial and personal data
- **Predict Retention**: Estimates how long a tenant will stay in months and years
- **Assess Risk**: Generates overall risk scores combining screening and retention factors
- **Calculate Revenue**: Projects expected rental income based on predicted stay duration
- **Provide Analytics**: Explores patterns in tenant data to identify key success factors

## Key Features

- Interactive tenant screening form with instant predictions
- Risk assessment gauge with color-coded warnings
- Financial impact analysis with revenue projections
- Comprehensive analytics dashboard with data visualizations
- Batch processing capabilities for multiple tenant evaluations
- Automated feature engineering for improved prediction accuracy

## How It Works

1. **Model Training**: Generates synthetic tenant data<sup>1</sup> and trains machine learning models
2. **Data Processing**: Cleans and engineers features from tenant information
3. **Dual Prediction**: Runs both screening and retention models
4. **Risk Scoring**: Combines predictions into overall risk assessment
5. **Business Intelligence**: Provides recommendations and financial projections

The application uses Random Forest, Gradient Boosting, and Logistic Regression algorithms, automatically selecting the best performers for screening and retention prediction tasks.

<sup>1</sup> Synthetic data was used due to privacy restrictions on real tenant information.

## Customization

### Modifying Models
- **New Algorithms**: Add different ML models to the screening and retention model dictionaries
- **Hyperparameter Tuning**: Implement Grid Search for better performance optimization
- **Custom Scoring**: Change evaluation metrics

### Dashboard Customization
- **Branding**: Update colors, logos, and styling
- **Thresholds**: Adjust risk categories and approval criteria based on your tolerance