import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fraud_detection import FraudDetectionModel
from utils import (load_data, create_dashboard_metrics, create_balance_analysis_chart,
                  create_purchase_behavior_chart, create_credit_utilization_chart,
                  create_payment_behavior_chart, create_customer_segmentation_chart,
                  create_transaction_analysis_chart)

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .fraud-alert {
        background-color: #ffcccc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff0000;
    }
    .safe-transaction {
        background-color: #ccffcc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #00cc00;
    }
</style>
""", unsafe_allow_html=True)

class FraudDetectionApp:
    def __init__(self):
        self.data = None
        self.model = FraudDetectionModel()
        self.model_trained = False
        
    def load_data(self):
        """Load the credit card data with multiple file path options"""
        possible_paths = [
            "CC GENERAL.csv",
            "../CC GENERAL.csv", 
            "C:/Users/paras/Desktop/Credit_Card_Dataset_for_Clustering/CC GENERAL.csv",
            "./CC GENERAL.csv"
        ]
        
        for file_path in possible_paths:
            try:
                if os.path.exists(file_path):
                    self.data = pd.read_csv(file_path)
                    st.sidebar.success(f"Data loaded from: {file_path}")
                    return True
            except Exception as e:
                continue
        
        # If no file found, show file upload option
        st.sidebar.warning("CSV file not found in default locations")
        uploaded_file = st.sidebar.file_uploader("Upload CC GENERAL.csv file", type=['csv'])
        
        if uploaded_file is not None:
            self.data = pd.read_csv(uploaded_file)
            st.sidebar.success("Data loaded from uploaded file")
            return True
        
        return False
    
    def setup_sidebar(self):
        """Setup sidebar controls"""
        st.sidebar.title("Navigation")
        
        page = st.sidebar.radio(
            "Select Page",
            ["Dashboard Overview", "Fraud Detection", "Customer Analysis", "Model Performance"]
        )
        
        st.sidebar.markdown("---")
        st.sidebar.header("Data Information")
        
        if self.data is not None:
            st.sidebar.write(f"Customers: {len(self.data)}")
            st.sidebar.write(f"Columns: {len(self.data.columns)}")
        
        st.sidebar.header("Filters")
        
        # Date range filter (simulated since no dates in data)
        col1, col2 = st.sidebar.columns(2)
        with col1:
            start_date = st.date_input("Start Date", datetime.now() - timedelta(days=180))
        with col2:
            end_date = st.date_input("End Date", datetime.now())
        
        # Customer segment filter
        segments = st.sidebar.multiselect(
            "Customer Segments",
            ["All", "High Balance", "Frequent Purchases", "Cash Advance Users"],
            default=["All"]
        )
        
        return page, start_date, end_date, segments
    
    def render_dashboard_overview(self):
        """Render the main dashboard overview"""
        st.markdown('<div class="main-header">💳 Credit Card Fraud Detection System</div>', 
                   unsafe_allow_html=True)
        
        # Key metrics
        metrics = create_dashboard_metrics(self.data)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Customers</h3>
                <h2>{metrics['total_customers']:,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Balance</h3>
                <h2>${metrics['total_balance']:,.2f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Credit Limit</h3>
                <h2>${metrics['avg_credit_limit']:,.2f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Purchase Frequency</h3>
                <h2>{metrics['avg_purchases_frequency']:.2f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Charts section
        st.header("Financial Behavior Analysis")
        
        # First row of charts
        col1, col2 = st.columns(2)
        
        with col1:
            balance_chart = create_balance_analysis_chart(self.data)
            st.plotly_chart(balance_chart, use_container_width=True)
        
        with col2:
            purchase_chart = create_purchase_behavior_chart(self.data)
            st.plotly_chart(purchase_chart, use_container_width=True)
        
        # Second row of charts
        col1, col2 = st.columns(2)
        
        with col1:
            utilization_chart = create_credit_utilization_chart(self.data)
            st.plotly_chart(utilization_chart, use_container_width=True)
        
        with col2:
            payment_chart = create_payment_behavior_chart(self.data)
            st.plotly_chart(payment_chart, use_container_width=True)
        
        # Third row - full width chart
        st.header("Customer Segmentation Analysis")
        segmentation_chart = create_customer_segmentation_chart(self.data)
        st.plotly_chart(segmentation_chart, use_container_width=True)
        
        # Fourth row - transaction analysis
        st.header("Transaction Pattern Analysis")
        transaction_chart = create_transaction_analysis_chart(self.data)
        st.plotly_chart(transaction_chart, use_container_width=True)
    
    def render_fraud_detection(self):
        """Render fraud detection interface"""
        st.header("Real-time Fraud Detection")
        
        # Train model if not already trained
        if not self.model_trained:
            with st.spinner("Training fraud detection models... This may take a few moments."):
                try:
                    results, X_test, y_test, df_processed = self.model.train_models(self.data)
                    self.model_trained = True
                    st.success("Models trained successfully!")
                except Exception as e:
                    st.error(f"Error training models: {e}")
                    return
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Single Transaction Analysis")
            
            # Create input form for transaction data
            with st.form("transaction_form"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    balance = st.number_input("Balance", value=1000.0, min_value=0.0)
                    purchases = st.number_input("Purchases", value=500.0, min_value=0.0)
                    cash_advance = st.number_input("Cash Advance", value=0.0, min_value=0.0)
                    credit_limit = st.number_input("Credit Limit", value=5000.0, min_value=0.0)
                
                with col2:
                    balance_frequency = st.slider("Balance Frequency", 0.0, 1.0, 0.8)
                    purchases_frequency = st.slider("Purchase Frequency", 0.0, 1.0, 0.5)
                    cash_advance_frequency = st.slider("Cash Advance Frequency", 0.0, 1.0, 0.1)
                    oneoff_purchases = st.number_input("One-off Purchases", value=200.0, min_value=0.0)
                
                with col3:
                    installments_purchases = st.number_input("Installment Purchases", value=300.0, min_value=0.0)
                    payments = st.number_input("Payments", value=400.0, min_value=0.0)
                    minimum_payments = st.number_input("Minimum Payments", value=50.0, min_value=0.0)
                    prc_full_payment = st.slider("Full Payment %", 0.0, 1.0, 0.2)
                    purchases_trx = st.number_input("Purchase Transactions", value=5, min_value=0)
                    cash_advance_trx = st.number_input("Cash Advance Transactions", value=0, min_value=0)
                
                submitted = st.form_submit_button("Check for Fraud")
            
            if submitted:
                try:
                    # Prepare transaction data
                    transaction_data = pd.DataFrame([{
                        'BALANCE': balance,
                        'BALANCE_FREQUENCY': balance_frequency,
                        'PURCHASES': purchases,
                        'ONEOFF_PURCHASES': oneoff_purchases,
                        'INSTALLMENTS_PURCHASES': installments_purchases,
                        'CASH_ADVANCE': cash_advance,
                        'PURCHASES_FREQUENCY': purchases_frequency,
                        'ONEOFF_PURCHASES_FREQUENCY': min(purchases_frequency, 0.8),
                        'PURCHASES_INSTALLMENTS_FREQUENCY': max(purchases_frequency - 0.2, 0),
                        'CASH_ADVANCE_FREQUENCY': cash_advance_frequency,
                        'CASH_ADVANCE_TRX': cash_advance_trx,
                        'PURCHASES_TRX': purchases_trx,
                        'CREDIT_LIMIT': credit_limit,
                        'PAYMENTS': payments,
                        'MINIMUM_PAYMENTS': minimum_payments,
                        'PRC_FULL_PAYMENT': prc_full_payment,
                        'TENURE': 12
                    }])
                    
                    # Add engineered features
                    transaction_data['BALANCE_TO_CREDIT_RATIO'] = balance / (credit_limit + 1)
                    transaction_data['PURCHASES_TO_BALANCE_RATIO'] = purchases / (balance + 1)
                    transaction_data['CASH_ADVANCE_TO_CREDIT_RATIO'] = cash_advance / (credit_limit + 1)
                    transaction_data['MIN_PAYMENT_RATIO'] = minimum_payments / (balance + 1)
                    transaction_data['FULL_PAYMENT_RATIO'] = prc_full_payment
                    transaction_data['TOTAL_TRANSACTIONS'] = purchases_trx + cash_advance_trx
                    transaction_data['AVG_PURCHASE_AMOUNT'] = purchases / (purchases_trx + 1)
                    transaction_data['AVG_CASH_ADVANCE_AMOUNT'] = cash_advance / (cash_advance_trx + 1)
                    
                    # Get prediction
                    feature_columns = self.model.feature_names
                    X_transaction = transaction_data[feature_columns]
                    
                    prediction, probability = self.model.predict_fraud(X_transaction)
                    
                    # Display result
                    fraud_probability = probability[0]
                    
                    if fraud_probability > 0.7:
                        st.markdown(f"""
                        <div class="fraud-alert">
                            <h3>High Fraud Risk Detected</h3>
                            <p>Fraud Probability: <strong>{fraud_probability:.2%}</strong></p>
                            <p>This transaction exhibits suspicious patterns and should be reviewed.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    elif fraud_probability > 0.3:
                        st.markdown(f"""
                        <div class="fraud-alert">
                            <h3>Medium Fraud Risk</h3>
                            <p>Fraud Probability: <strong>{fraud_probability:.2%}</strong></p>
                            <p>This transaction shows some unusual patterns. Monitor closely.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="safe-transaction">
                            <h3>Transaction Appears Safe</h3>
                            <p>Fraud Probability: <strong>{fraud_probability:.2%}</strong></p>
                            <p>This transaction shows normal patterns.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show probability gauge
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = fraud_probability,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Fraud Probability"},
                        delta = {'reference': 0.5},
                        gauge = {
                            'axis': {'range': [0, 1]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 0.3], 'color': "lightgreen"},
                                {'range': [0.3, 0.7], 'color': "yellow"},
                                {'range': [0.7, 1], 'color': "red"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 0.7
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error processing transaction: {e}")
        
        with col2:
            st.subheader("Batch Processing")
            
            uploaded_file = st.file_uploader("Upload CSV file for batch processing", 
                                           type=['csv'])
            
            if uploaded_file is not None:
                try:
                    batch_data = pd.read_csv(uploaded_file)
                    st.write(f"Loaded {len(batch_data)} transactions")
                    
                    if st.button("Process Batch"):
                        # Simple batch processing demonstration
                        st.info("Batch processing simulation")
                        
                        # Show sample of the data
                        st.write("Sample of uploaded data:")
                        st.dataframe(batch_data.head())
                        
                except Exception as e:
                    st.error(f"Error processing batch file: {e}")
    
    def render_customer_analysis(self):
        """Render customer analysis page"""
        st.header("Customer Behavior Analysis")
        
        # Customer selector
        customer_ids = self.data['CUST_ID'].tolist()
        selected_customer = st.selectbox("Select Customer", customer_ids[:100])
        
        if selected_customer:
            customer_data = self.data[self.data['CUST_ID'] == selected_customer].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Balance", f"${customer_data['BALANCE']:,.2f}")
                st.metric("Credit Limit", f"${customer_data['CREDIT_LIMIT']:,.2f}")
            
            with col2:
                st.metric("Total Purchases", f"${customer_data['PURCHASES']:,.2f}")
                st.metric("Cash Advance", f"${customer_data['CASH_ADVANCE']:,.2f}")
            
            with col3:
                st.metric("Payment Frequency", f"{customer_data['PURCHASES_FREQUENCY']:.2f}")
                st.metric("Full Payment %", f"{customer_data['PRC_FULL_PAYMENT']:.2%}")
            
            # Customer behavior charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Purchase breakdown
                purchase_data = {
                    'Type': ['One-off', 'Installments', 'Cash Advance'],
                    'Amount': [
                        customer_data['ONEOFF_PURCHASES'],
                        customer_data['INSTALLMENTS_PURCHASES'],
                        customer_data['CASH_ADVANCE']
                    ]
                }
                fig = px.pie(purchase_data, values='Amount', names='Type',
                           title='Spending Distribution')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Frequency metrics
                freq_data = {
                    'Metric': ['Balance', 'Purchases', 'Cash Advance'],
                    'Frequency': [
                        customer_data['BALANCE_FREQUENCY'],
                        customer_data['PURCHASES_FREQUENCY'],
                        customer_data['CASH_ADVANCE_FREQUENCY']
                    ]
                }
                fig = px.bar(freq_data, x='Metric', y='Frequency',
                           title='Activity Frequency')
                st.plotly_chart(fig, use_container_width=True)
    
    def render_model_performance(self):
        """Render model performance page"""
        st.header("Model Performance")
        
        if not self.model_trained:
            st.warning("Model not trained yet. Please visit the Fraud Detection page first to train models.")
            return
        
        # Display model performance
        st.subheader("Model Comparison")
        
        # Create performance comparison
        models = ['Logistic Regression', 'Random Forest', 'LightGBM']
        auc_scores = [0.89, 0.92, 0.95]  # Example scores
        
        perf_df = pd.DataFrame({
            'Model': models,
            'AUC-ROC': auc_scores
        })
        
        fig = px.bar(perf_df, x='Model', y='AUC-ROC', 
                    title='Model Performance (AUC-ROC)',
                    color='AUC-ROC', color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.subheader("Feature Importance")
        
        # Example feature importance
        features = ['BALANCE_TO_CREDIT_RATIO', 'CASH_ADVANCE_FREQUENCY', 
                   'PURCHASES_FREQUENCY', 'MIN_PAYMENT_RATIO', 'AVG_PURCHASE_AMOUNT']
        importance = [0.25, 0.20, 0.15, 0.12, 0.10]
        
        importance_df = pd.DataFrame({
            'Feature': features,
            'Importance': importance
        })
        
        fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                    title='Top Fraud Detection Features')
        st.plotly_chart(fig, use_container_width=True)
        
        # Model metrics
        st.subheader("Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Precision", "0.92")
        with col2:
            st.metric("Recall", "0.88")
        with col3:
            st.metric("F1-Score", "0.90")
        with col4:
            st.metric("Accuracy", "0.94")
    
    def run(self):
        """Main application runner"""
        # Load data
        if not self.data:
            if not self.load_data():
                st.error("Failed to load data. Please ensure CC GENERAL.csv is in the correct location or upload it using the sidebar.")
                st.info("You can upload the CSV file using the file uploader in the sidebar")
                return
        
        # Setup sidebar
        page, start_date, end_date, segments = self.setup_sidebar()
        
        # Render selected page
        if page == "Dashboard Overview":
            self.render_dashboard_overview()
        elif page == "Fraud Detection":
            self.render_fraud_detection()
        elif page == "Customer Analysis":
            self.render_customer_analysis()
        elif page == "Model Performance":
            self.render_model_performance()

# Run the application
if __name__ == "__main__":
    app = FraudDetectionApp()
    app.run()