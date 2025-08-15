import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Tenant Screening & Retention Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "screening_model" not in st.session_state:
    st.session_state.screening_model = None
if "retention_model" not in st.session_state:
    st.session_state.retention_model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = StandardScaler()
if "label_encoders" not in st.session_state:
    st.session_state.label_encoders = {}
if "feature_names" not in st.session_state:
    st.session_state.feature_names = []
if "is_trained" not in st.session_state:
    st.session_state.is_trained = False
if "training_data" not in st.session_state:
    st.session_state.training_data = None

def generate_sample_data(n_samples=1000):
    np.random.seed(42)
    
    ages = np.random.normal(35, 12, n_samples).astype(int)
    ages = np.clip(ages, 18, 75)
    
    incomes = np.random.lognormal(10.5, 0.6, n_samples)
    incomes = np.clip(incomes, 20000, 200000)
    
    credit_scores = np.random.normal(650, 120, n_samples).astype(int)
    credit_scores = np.clip(credit_scores, 300, 850)
    
    employment_status = []
    for i in range(n_samples):
        if incomes[i] > 80000:
            status = np.random.choice(["Full-time", "Self-employed"], p=[0.8, 0.2])
        elif incomes[i] > 40000:
            status = np.random.choice(["Full-time", "Part-time", "Contract"], p=[0.7, 0.2, 0.1])
        else:
            status = np.random.choice(["Full-time", "Part-time", "Unemployed"], p=[0.5, 0.3, 0.2])
        employment_status.append(status)
    
    previous_rentals = np.random.poisson(2.5, n_samples)
    previous_rentals = np.clip(previous_rentals, 0, 10)
    
    late_payments = []
    for score in credit_scores:
        if score > 750:
            late = np.random.poisson(0.5)
        elif score > 650:
            late = np.random.poisson(1.2)
        else:
            late = np.random.poisson(2.8)
        late_payments.append(min(late, 12))
    
    evictions = []
    for i in range(n_samples):
        prob = max(0, (700 - credit_scores[i]) / 1000 + late_payments[i] / 50)
        evictions.append(1 if np.random.random() < prob else 0)
    
    pet_owner = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    smoker = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    references_quality = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.15, 0.3, 0.35, 0.1])
    job_tenure = np.random.exponential(24, n_samples).astype(int)
    job_tenure = np.clip(job_tenure, 1, 120)
    debt_to_income = np.random.beta(2, 5, n_samples) * 0.8
    
    retention_months = []
    good_tenant = []
    
    for i in range(n_samples):
        base_retention = 12
        retention_boost = 0
        if credit_scores[i] > 700: retention_boost += 6
        if late_payments[i] == 0: retention_boost += 4
        if employment_status[i] == "Full-time": retention_boost += 3
        if debt_to_income[i] < 0.3: retention_boost += 2
        if references_quality[i] >= 4: retention_boost += 2
        
        retention_penalty = 0
        if evictions[i] == 1: retention_penalty += 8
        if late_payments[i] > 3: retention_penalty += 4
        if employment_status[i] == "Unemployed": retention_penalty += 6
        if debt_to_income[i] > 0.5: retention_penalty += 3
        
        final_retention = base_retention + retention_boost - retention_penalty
        final_retention = max(1, final_retention + np.random.normal(0, 3))
        retention_months.append(int(final_retention))
        
        score = 0
        if credit_scores[i] > 650: score += 1
        if late_payments[i] <= 2: score += 1
        if evictions[i] == 0: score += 1
        if employment_status[i] in ["Full-time", "Self-employed"]: score += 1
        if debt_to_income[i] < 0.4: score += 1
        if references_quality[i] >= 3: score += 1
        
        good_tenant.append(1 if score >= 4 else 0)
    
    data = pd.DataFrame({
        "age": ages,
        "annual_income": incomes.astype(int),
        "credit_score": credit_scores,
        "employment_status": employment_status,
        "previous_rentals": previous_rentals,
        "late_payments_12m": late_payments,
        "eviction_history": evictions,
        "pet_owner": pet_owner,
        "smoker": smoker,
        "references_quality": references_quality,
        "job_tenure_months": job_tenure,
        "debt_to_income_ratio": np.round(debt_to_income, 3),
        "retention_months": retention_months,
        "good_tenant": good_tenant
    })
    
    return data

def engineer_features(data):
    data = data.copy()
    
    data["income_stability"] = np.where(data["annual_income"] > 50000, 1, 0)
    data["credit_tier"] = pd.cut(data["credit_score"], 
                               bins=[0, 580, 670, 740, 850], 
                               labels=["Poor", "Fair", "Good", "Excellent"])
    
    employment_stability = {
        "Full-time": 3,
        "Self-employed": 2,
        "Contract": 1,
        "Part-time": 1,
        "Unemployed": 0
    }
    data["employment_stability"] = data["employment_status"].map(employment_stability)
    
    data["risk_score"] = (
        (data["late_payments_12m"] * 2) +
        (data["eviction_history"] * 10) +
        (data["debt_to_income_ratio"] * 5) +
        np.where(data["credit_score"] < 600, 5, 0) +
        np.where(data["employment_status"] == "Unemployed", 8, 0)
    )
    
    data["rental_experience"] = np.where(data["previous_rentals"] >= 2, 1, 0)
    data["age_group"] = pd.cut(data["age"], 
                             bins=[0, 25, 35, 50, 100], 
                             labels=["Young", "Adult", "Middle-aged", "Senior"])
    data["job_stable"] = np.where(data["job_tenure_months"] >= 12, 1, 0)
    
    return data

def prepare_features(data, target_cols=["good_tenant", "retention_months"]):
    feature_cols = [col for col in data.columns if col not in target_cols]
    X = data[feature_cols].copy()
    y = data[target_cols].copy()
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    
    for col in categorical_cols:
        if col not in st.session_state.label_encoders:
            st.session_state.label_encoders[col] = LabelEncoder()
            X[col] = st.session_state.label_encoders[col].fit_transform(X[col].astype(str))
        else:
            X[col] = st.session_state.label_encoders[col].transform(X[col].astype(str))
    
    st.session_state.feature_names = X.columns.tolist()
    
    # Scale features
    X_scaled = st.session_state.scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=st.session_state.feature_names, index=X.index)
    
    return X_scaled, y

def train_models(data):
    st.session_state.training_data = data
    
    data_featured = engineer_features(data)
    
    X, y = prepare_features(data_featured)
    
    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y["good_tenant"])
    
    # Training models
    screening_models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000)
    }
    
    best_screening_score = 0
    for name, model in screening_models.items():
        cv_scores = cross_val_score(model, X_train, y_train["good_tenant"], cv=5, scoring="roc_auc")
        if cv_scores.mean() > best_screening_score:
            best_screening_score = cv_scores.mean()
            st.session_state.screening_model = model
    
    st.session_state.screening_model.fit(X_train, y_train["good_tenant"])
    
    retention_models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        "Ridge": Ridge(random_state=42)
    }
    
    best_retention_score = -np.inf
    for name, model in retention_models.items():
        cv_scores = cross_val_score(model, X_train, y_train["retention_months"], cv=5, scoring="r2")
        if cv_scores.mean() > best_retention_score:
            best_retention_score = cv_scores.mean()
            st.session_state.retention_model = model
    
    st.session_state.retention_model.fit(X_train, y_train["retention_months"])
    
    st.session_state.is_trained = True
    
    screening_pred = st.session_state.screening_model.predict_proba(X_test)[:, 1]
    screening_auc = roc_auc_score(y_test["good_tenant"], screening_pred)
    
    retention_pred = st.session_state.retention_model.predict(X_test)
    retention_r2 = r2_score(y_test["retention_months"], retention_pred)
    retention_mae = mean_absolute_error(y_test["retention_months"], retention_pred)
    
    return {
        "screening_auc": screening_auc,
        "retention_r2": retention_r2,
        "retention_mae": retention_mae,
        "test_data": (X_test, y_test)
    }

def predict_tenant(tenant_data):
    if not st.session_state.is_trained:
        raise ValueError("Models not trained yet!")
    
    df = pd.DataFrame([tenant_data])
    df_featured = engineer_features(df)
    
    feature_cols = [col for col in df_featured.columns 
                   if col not in ["good_tenant", "retention_months"]]
    X = df_featured[feature_cols].copy()
    
    # Encoding
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if col in st.session_state.label_encoders:
            X[col] = st.session_state.label_encoders[col].transform(X[col].astype(str))
    
    # Scaling
    X_scaled = st.session_state.scaler.transform(X)
    
    screening_prob = st.session_state.screening_model.predict_proba(X_scaled)[0, 1]
    screening_pred = st.session_state.screening_model.predict(X_scaled)[0]
    retention_pred = st.session_state.retention_model.predict(X_scaled)[0]
    
    screening_risk = 100 - (screening_prob * 100) if screening_pred == 0 else (1 - screening_prob) * 100
    
    if retention_pred <= 3:
        retention_risk = 90
    elif retention_pred <= 6:
        retention_risk = 70
    elif retention_pred <= 12:
        retention_risk = 40
    elif retention_pred <= 24:
        retention_risk = 20
    else:
        retention_risk = 10
    
    overall_risk = (screening_risk * 0.6) + (retention_risk * 0.4)
    
    if overall_risk >= 80:
        risk_category = "VERY HIGH RISK"
        recommendation = "REJECT"
    elif overall_risk >= 60:
        risk_category = "HIGH RISK"
        recommendation = "REJECT"
    elif overall_risk >= 40:
        risk_category = "MEDIUM RISK"
        recommendation = "CONDITIONAL APPROVAL"
    elif overall_risk >= 20:
        risk_category = "LOW RISK"
        recommendation = "APPROVE"
    else:
        risk_category = "VERY LOW RISK"
        recommendation = "APPROVE"
    
    return {
        "screening_probability": screening_prob,
        "screening_recommendation": "APPROVE" if screening_pred == 1 else "REJECT",
        "retention_months": retention_pred,
        "retention_years": retention_pred / 12,
        "overall_risk_score": overall_risk,
        "risk_category": risk_category,
        "final_recommendation": recommendation,
        "expected_revenue": retention_pred * 1500
    }

# Streamlit Section Below
def main():
    st.title("Tenant Screening & Retention Predictor")
    
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "Home",
        "Train Models", 
        "Screen Tenant",
        "Analytics Dashboard"
    ])
    
    if page == "Home":
        show_home()
    elif page == "Train Models":
        show_training()
    elif page == "Screen Tenant":
        show_screening()
    elif page == "Analytics Dashboard":
        show_analytics()

def show_home():
    st.markdown("""
    ## Welcome to the Tenant Screening & Retention Prediction System
    
    This comprehensive system helps property managers make informed decisions about potential tenants by:
    
    ### Key Features
    - **Tenant Screening**: Binary classification to approve/reject potential tenants
    - **Retention Prediction**: Forecast how long a tenant will stay (in months)
    - **Risk Assessment**: Overall risk scoring combining multiple factors
    - **Business Insights**: Revenue projections and cost-benefit analysis
    
    ### How It Works
    1. **Train Models**: Generate sample data and train ML models
    2. **Screen Tenants**: Input tenant information for instant predictions
    3. **View Analytics**: Explore data insights and model performance
    4. **Batch Processing**: Analyze multiple tenants simultaneously
    
    ### Technology Stack
    - **Machine Learning**: Random Forest, Gradient Boosting, Logistic Regression
    - **Features**: Credit score, income, employment, rental history, behavioral patterns
    - **Metrics**: AUC for screening, R² and MAE for retention prediction
    """)
    
    if st.session_state.is_trained:
        st.success("Models are trained and ready to use!")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Screening Model", "Ready")
        with col2:
            st.metric("Retention Model", "Ready")
        with col3:
            st.metric("System Status", "Operational")
    else:
        st.warning("Models need to be trained first. Go to \"Train Models\" page.")

def show_training():
    st.header("Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Training Configuration")
        n_samples = st.slider("Number of training samples", 500, 5000, 1000, 100)
        
        if st.button("Generate Data & Train Models", type="primary"):
            with st.spinner("Generating sample data..."):
                data = generate_sample_data(n_samples)
                st.success(f"Generated {len(data)} tenant records")
                
                st.subheader("Data Preview")
                st.dataframe(data.head())
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Good Tenant Rate", f"{data['good_tenant'].mean():.1%}")
                    st.metric("Average Income", f"${data['annual_income'].mean():,.0f}")
                with col_b:
                    st.metric("Average Retention", f"{data['retention_months'].mean():.1f} months")
                    st.metric("Average Credit Score", f"{data['credit_score'].mean():.0f}")
            
            with st.spinner("Training machine learning models..."):
                results = train_models(data)
                
                st.success("Models trained successfully!")
                
                st.subheader("Training Results")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Screening AUC", f"{results['screening_auc']:.3f}")
                with col_b:
                    st.metric("Retention R²", f"{results['retention_r2']:.3f}")
                with col_c:
                    st.metric("Retention MAE", f"{results['retention_mae']:.1f} months")
    
    with col2:
        st.subheader("Training Info")
        st.info("""
        **What happens during training:**
        
        1. **Data Generation**: Creates realistic tenant profiles with demographics, financial info, and rental history
        
        2. **Feature Engineering**: Adds derived features like risk scores and stability indicators
        
        3. **Model Training**: Trains multiple algorithms and selects the best performers
        
        4. **Evaluation**: Tests models on unseen data to measure performance
        """)
        
        if st.session_state.is_trained:
            st.success("Models are currently trained and ready!")

def show_screening():
    st.header("Tenant Screening")
    
    if not st.session_state.is_trained:
        st.error("Please train the models first in the \"Train Models\" page.")
        return
    
    st.subheader("Enter Tenant Information")
    
    with st.form("tenant_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Personal Information")
            age = st.number_input("Age", min_value=18, max_value=80, value=30)
            annual_income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=50000, step=1000)
            employment_status = st.selectbox("Employment Status", 
                                           ["Full-time", "Part-time", "Self-employed", "Contract", "Unemployed"])
            job_tenure_months = st.number_input("Job Tenure (months)", min_value=0, max_value=240, value=24)
            
        with col2:
            st.subheader("Financial Information")
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
            debt_to_income_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.3, 0.01)
            late_payments_12m = st.number_input("Late Payments (last 12 months)", min_value=0, max_value=12, value=0)
            
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Rental History")
            previous_rentals = st.number_input("Previous Rentals", min_value=0, max_value=20, value=2)
            eviction_history = st.selectbox("Eviction History", [0, 1], format_func=lambda x: "Yes" if x else "No")
            references_quality = st.selectbox("References Quality", [1, 2, 3, 4, 5], index=2)
            
        with col4:
            st.subheader("Other Factors")
            pet_owner = st.selectbox("Pet Owner", [0, 1], format_func=lambda x: "Yes" if x else "No")
            smoker = st.selectbox("Smoker", [0, 1], format_func=lambda x: "Yes" if x else "No")
        
        submitted = st.form_submit_button("Analyze Tenant", type="primary")
        
        if submitted:
            tenant_data = {
                "age": age,
                "annual_income": annual_income,
                "credit_score": credit_score,
                "employment_status": employment_status,
                "previous_rentals": previous_rentals,
                "late_payments_12m": late_payments_12m,
                "eviction_history": eviction_history,
                "pet_owner": pet_owner,
                "smoker": smoker,
                "references_quality": references_quality,
                "job_tenure_months": job_tenure_months,
                "debt_to_income_ratio": debt_to_income_ratio
            }
            
            with st.spinner("Analyzing tenant..."):
                results = predict_tenant(tenant_data)
            
            st.subheader("Screening Results")
            
            if results["final_recommendation"] == "APPROVE":
                st.success(f"RECOMMENDATION: {results['final_recommendation']}")
            elif results["final_recommendation"] == "CONDITIONAL APPROVAL":
                st.warning(f"RECOMMENDATION: {results['final_recommendation']}")
            else:
                st.error(f"RECOMMENDATION: {results['final_recommendation']}")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Approval Probability", f"{results['screening_probability']:.1%}")
            with col2:
                st.metric("Predicted Retention", f"{results['retention_months']:.1f} months")
            with col3:
                st.metric("Risk Score", f"{results['overall_risk_score']:.1f}/100")
            with col4:
                st.metric("Expected Revenue", f"${results['expected_revenue']:,.0f}")
            
            st.subheader("Risk Assessment")
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = results["overall_risk_score"],
                domain = {"x": [0, 1], "y": [0, 1]},
                title = {"text": "Overall Risk Score"},
                delta = {"reference": 50},
                gauge = {
                    "axis": {"range": [None, 100]},
                    "bar": {"color": "darkblue"},
                    "steps": [
                        {"range": [0, 20], "color": "lightgreen"},
                        {"range": [20, 40], "color": "yellow"},
                        {"range": [40, 60], "color": "orange"},
                        {"range": [60, 80], "color": "red"},
                        {"range": [80, 100], "color": "darkred"}
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 90
                    }
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Screening Analysis")
                st.write(f"**Decision**: {results['screening_recommendation']}")
                st.write(f"**Confidence**: {results['screening_probability']:.1%}")
                
                if results["screening_probability"] > 0.7:
                    st.success("High confidence in approval")
                elif results["screening_probability"] > 0.3:
                    st.warning("Moderate confidence - review carefully")
                else:
                    st.error("Low confidence - high risk tenant")
            
            with col2:
                st.subheader("Retention Analysis")
                st.write(f"**Predicted Stay**: {results['retention_months']:.1f} months ({results['retention_years']:.1f} years)")
                
                if results["retention_months"] > 18:
                    st.success("Long-term tenant expected")
                elif results["retention_months"] > 6:
                    st.warning("Medium-term tenant")
                else:
                    st.error("Short-term tenant - high turnover risk")

def show_analytics():
    st.header("Analytics Dashboard")
    
    if not st.session_state.is_trained:
        st.error("Please train the models first in the \"Train Models\" page.")
        return
    
    if st.button("Generate Analytics Data"):
        with st.spinner("Generating analytics data..."):
            data = generate_sample_data(1000)
            
            st.success("Analytics data generated!")
            
            st.subheader("Dataset Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Tenants", len(data))
            with col2:
                st.metric("Good Tenant Rate", f"{data['good_tenant'].mean():.1%}")
            with col3:
                st.metric("Avg Retention", f"{data['retention_months'].mean():.1f} months")
            with col4:
                st.metric("Avg Credit Score", f"{data['credit_score'].mean():.0f}")
            
            tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlations", "Financial Analysis", "Retention Patterns"])
            
            with tab1:
                st.subheader("Feature Distributions")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.histogram(data, x="credit_score", nbins=30, 
                                     title="Credit Score Distribution",
                                     color="good_tenant", 
                                     color_discrete_map={0: "red", 1: "green"})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    fig = px.histogram(data, x="age", nbins=20, 
                                     title="Age Distribution",
                                     color="good_tenant",
                                     color_discrete_map={0: "red", 1: "green"})
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.histogram(data, x="annual_income", nbins=30, 
                                     title="Income Distribution",
                                     color="good_tenant",
                                     color_discrete_map={0: "red", 1: "green"})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    fig = px.histogram(data, x="retention_months", nbins=25, 
                                     title="Retention Distribution")
                    st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                st.subheader("Feature Correlations")
                
                numerical_cols = data.select_dtypes(include=[np.number]).columns
                corr_matrix = data[numerical_cols].corr()
                
                fig = px.imshow(corr_matrix, 
                               title="Feature Correlation Matrix",
                               color_continuous_scale="RdBu_r",
                               aspect="auto")
                st.plotly_chart(fig, use_container_width=True)
                
                good_tenant_corr = corr_matrix["good_tenant"].drop("good_tenant").abs().sort_values(ascending=False)
                
                st.subheader("Top Predictors of Good Tenants")
                for i, (feature, corr) in enumerate(good_tenant_corr.head(10).items()):
                    st.write(f"{i+1}. **{feature.replace('_', ' ').title()}**: {corr:.3f}")
            
            with tab3:
                st.subheader("Financial Analysis")
                
                fig = px.scatter(data, x="annual_income", y="credit_score", 
                               color="good_tenant", size="retention_months",
                               title="Income vs Credit Score",
                               color_discrete_map={0: "red", 1: "green"})
                st.plotly_chart(fig, use_container_width=True)
                
                emp_analysis = data.groupby("employment_status").agg({
                    "good_tenant": "mean",
                    "retention_months": "mean",
                    "annual_income": "mean"
                }).round(2)
                
                st.subheader("Employment Status Analysis")
                
                st.dataframe(emp_analysis)
                
                fig = px.box(data, x="good_tenant", y="debt_to_income_ratio",
                           title="Debt-to-Income Ratio by Tenant Quality")
                st.plotly_chart(fig, use_container_width=True)
            
            with tab4:
                st.subheader("Retention Patterns")
                
                data["credit_range"] = pd.cut(data["credit_score"], 
                                            bins=[300, 580, 670, 740, 850],
                                            labels=["Poor", "Fair", "Good", "Excellent"])
                
                retention_by_credit = data.groupby("credit_range")["retention_months"].mean()
                
                fig = px.bar(x=retention_by_credit.index, y=retention_by_credit.values,
                           title="Average Retention by Credit Score Range")
                st.plotly_chart(fig, use_container_width=True)
                
                fig = px.scatter(data, x="annual_income", y="retention_months",
                               color="good_tenant", 
                               title="Retention vs Income",
                               color_discrete_map={0: "red", 1: "green"})
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Risk Factors Impact on Retention")
                
                risk_factors = ["late_payments_12m", "eviction_history", "debt_to_income_ratio"]
                for factor in risk_factors:
                    if factor in data.columns:
                        fig = px.box(data, x=factor, y="retention_months",
                                   title=f"Retention by {factor.replace('_', ' ').title()}")
                        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()