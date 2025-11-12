import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def load_data(file_path):
    """Load and preprocess the credit card data"""
    df = pd.read_csv(file_path)
    return df

def create_dashboard_metrics(df):
    """Create key metrics for dashboard"""
    metrics = {
        'total_customers': len(df),
        'total_balance': df['BALANCE'].sum(),
        'avg_balance': df['BALANCE'].mean(),
        'total_purchases': df['PURCHASES'].sum(),
        'avg_credit_limit': df['CREDIT_LIMIT'].mean(),
        'avg_purchases_frequency': df['PURCHASES_FREQUENCY'].mean()
    }
    return metrics

def create_balance_analysis_chart(df):
    """Create balance distribution chart"""
    fig = px.histogram(df, x='BALANCE', nbins=50, 
                      title='Customer Balance Distribution',
                      labels={'BALANCE': 'Account Balance'},
                      color_discrete_sequence=['#3366CC'])
    fig.update_layout(showlegend=False)
    return fig

def create_purchase_behavior_chart(df):
    """Create purchase behavior analysis chart"""
    fig = px.scatter(df, x='PURCHASES', y='ONEOFF_PURCHASES',
                    size='INSTALLMENTS_PURCHASES', color='PURCHASES_FREQUENCY',
                    title='Purchase Behavior Analysis',
                    labels={
                        'PURCHASES': 'Total Purchases',
                        'ONEOFF_PURCHASES': 'One-off Purchases',
                        'PURCHASES_FREQUENCY': 'Purchase Frequency'
                    },
                    color_continuous_scale='Viridis')
    return fig

def create_credit_utilization_chart(df):
    """Create credit utilization analysis"""
    df_util = df.copy()
    df_util['CREDIT_UTILIZATION'] = (df_util['BALANCE'] / df_util['CREDIT_LIMIT']).clip(0, 1)
    
    fig = px.box(df_util, y='CREDIT_UTILIZATION', 
                title='Credit Utilization Distribution',
                labels={'CREDIT_UTILIZATION': 'Credit Utilization Ratio'})
    return fig

def create_payment_behavior_chart(df):
    """Create payment behavior analysis"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Payment Amounts', 'Minimum Payments', 
                       'Full Payment Percentage', 'Payment Frequency'),
        specs=[[{"type": "histogram"}, {"type": "histogram"}],
               [{"type": "histogram"}, {"type": "histogram"}]]
    )
    
    fig.add_trace(go.Histogram(x=df['PAYMENTS'], name='Payments'), row=1, col=1)
    fig.add_trace(go.Histogram(x=df['MINIMUM_PAYMENTS'], name='Min Payments'), row=1, col=2)
    fig.add_trace(go.Histogram(x=df['PRC_FULL_PAYMENT'], name='Full Payment %'), row=2, col=1)
    fig.add_trace(go.Histogram(x=df['PURCHASES_FREQUENCY'], name='Purchase Freq'), row=2, col=2)
    
    fig.update_layout(height=600, title_text="Payment Behavior Analysis")
    return fig

def create_customer_segmentation_chart(df):
    """Create customer segmentation based on spending behavior"""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    # Select features for clustering
    features = ['BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS']
    X = df[features].fillna(0)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['CLUSTER'] = kmeans.fit_predict(X_scaled)
    
    # Create 3D scatter plot
    fig = px.scatter_3d(df, x='BALANCE', y='PURCHASES', z='CASH_ADVANCE',
                       color='CLUSTER', title='Customer Segmentation (3D Clustering)',
                       labels={'CLUSTER': 'Customer Segment'},
                       color_continuous_scale='Plasma')
    
    return fig

def create_transaction_analysis_chart(df):
    """Create transaction pattern analysis"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Purchase vs Cash Advance', 'Transaction Frequency',
                       'One-off vs Installment Purchases', 'Cash Advance Transactions'),
        specs=[[{"type": "scatter"}, {"type": "histogram"}],
               [{"type": "scatter"}, {"type": "histogram"}]]
    )
    
    # Purchase vs Cash Advance
    fig.add_trace(go.Scatter(x=df['PURCHASES'], y=df['CASH_ADVANCE'],
                            mode='markers', name='Purchases vs Cash Advance'),
                 row=1, col=1)
    
    # Purchase Frequency
    fig.add_trace(go.Histogram(x=df['PURCHASES_FREQUENCY'], name='Purchase Frequency'),
                 row=1, col=2)
    
    # One-off vs Installment
    fig.add_trace(go.Scatter(x=df['ONEOFF_PURCHASES'], y=df['INSTALLMENTS_PURCHASES'],
                            mode='markers', name='One-off vs Installment'),
                 row=2, col=1)
    
    # Cash Advance Transactions
    fig.add_trace(go.Histogram(x=df['CASH_ADVANCE_TRX'], name='Cash Advance Trx'),
                 row=2, col=2)
    
    fig.update_layout(height=600, title_text="Transaction Pattern Analysis")
    return fig