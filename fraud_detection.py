import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from imblearn.over_sampling import SMOTE
import joblib
import shap

class FraudDetectionModel:
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.feature_names = []
        self.explainer = None
        
    def create_features(self, df):
        """Create additional features for fraud detection"""
        df = df.copy()
        
        # Handle missing values
        df['MINIMUM_PAYMENTS'].fillna(df['MINIMUM_PAYMENTS'].median(), inplace=True)
        df['CREDIT_LIMIT'].fillna(df['CREDIT_LIMIT'].median(), inplace=True)
        
        # Create new features
        df['BALANCE_TO_CREDIT_RATIO'] = df['BALANCE'] / (df['CREDIT_LIMIT'] + 1)
        df['PURCHASES_TO_BALANCE_RATIO'] = df['PURCHASES'] / (df['BALANCE'] + 1)
        df['CASH_ADVANCE_TO_CREDIT_RATIO'] = df['CASH_ADVANCE'] / (df['CREDIT_LIMIT'] + 1)
        df['MIN_PAYMENT_RATIO'] = df['MINIMUM_PAYMENTS'] / (df['BALANCE'] + 1)
        df['FULL_PAYMENT_RATIO'] = df['PRC_FULL_PAYMENT']
        df['TOTAL_TRANSACTIONS'] = df['PURCHASES_TRX'] + df['CASH_ADVANCE_TRX']
        
        # Behavioral features
        df['AVG_PURCHASE_AMOUNT'] = df['PURCHASES'] / (df['PURCHASES_TRX'] + 1)
        df['AVG_CASH_ADVANCE_AMOUNT'] = df['CASH_ADVANCE'] / (df['CASH_ADVANCE_TRX'] + 1)
        
        return df
    
    def create_fraud_labels(self, df):
        """
        Create synthetic fraud labels based on unusual patterns
        This simulates fraud detection since the original dataset doesn't have fraud labels
        """
        # Define fraud patterns
        conditions = [
            # Unusually high cash advance ratio
            (df['CASH_ADVANCE_TO_CREDIT_RATIO'] > 0.8),
            # Very low balance frequency but high purchases
            (df['BALANCE_FREQUENCY'] < 0.3) & (df['PURCHASES'] > df['PURCHASES'].quantile(0.8)),
            # High purchases with low payment ratio
            (df['PURCHASES'] > df['PURCHASES'].quantile(0.9)) & (df['MIN_PAYMENT_RATIO'] < 0.1),
            # Unusual transaction patterns
            (df['PURCHASES_FREQUENCY'] < 0.2) & (df['CASH_ADVANCE_FREQUENCY'] > 0.8),
            # High balance with very low activity
            (df['BALANCE'] > df['BALANCE'].quantile(0.9)) & (df['PURCHASES_FREQUENCY'] < 0.1)
        ]
        
        fraud_label = np.zeros(len(df))
        for condition in conditions:
            fraud_label[condition] = 1
        
        # Add some randomness to make it more realistic
        np.random.seed(42)
        random_frauds = np.random.choice(len(df), size=int(len(df)*0.02), replace=False)
        fraud_label[random_frauds] = 1
        
        return fraud_label
    
    def prepare_data(self, df):
        """Prepare data for model training"""
        # Create features
        df_processed = self.create_features(df)
        
        # Select features for modeling
        feature_columns = [
            'BALANCE', 'BALANCE_FREQUENCY', 'PURCHASES', 'ONEOFF_PURCHASES',
            'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'PURCHASES_FREQUENCY',
            'ONEOFF_PURCHASES_FREQUENCY', 'PURCHASES_INSTALLMENTS_FREQUENCY',
            'CASH_ADVANCE_FREQUENCY', 'CASH_ADVANCE_TRX', 'PURCHASES_TRX',
            'CREDIT_LIMIT', 'PAYMENTS', 'MINIMUM_PAYMENTS', 'PRC_FULL_PAYMENT',
            'TENURE', 'BALANCE_TO_CREDIT_RATIO', 'PURCHASES_TO_BALANCE_RATIO',
            'CASH_ADVANCE_TO_CREDIT_RATIO', 'MIN_PAYMENT_RATIO', 'FULL_PAYMENT_RATIO',
            'TOTAL_TRANSACTIONS', 'AVG_PURCHASE_AMOUNT', 'AVG_CASH_ADVANCE_AMOUNT'
        ]
        
        X = df_processed[feature_columns]
        self.feature_names = feature_columns
        
        # Create fraud labels
        y = self.create_fraud_labels(df_processed)
        
        return X, y, df_processed
    
    def train_models(self, df):
        """Train multiple models for fraud detection"""
        X, y, df_processed = self.prepare_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Handle class imbalance with SMOTE
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        # Train models
        models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'lightgbm': lgb.LGBMClassifier(random_state=42)
        }
        
        results = {}
        for name, model in models.items():
            model.fit(X_train_resampled, y_train_resampled)
            self.models[name] = model
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Store results
            results[name] = {
                'model': model,
                'auc_roc': roc_auc_score(y_test, y_pred_proba),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
        
        # Create SHAP explainer for the best model
        best_model = self.models['lightgbm']
        self.explainer = shap.TreeExplainer(best_model)
        
        return results, X_test, y_test, df_processed
    
    def predict_fraud(self, transaction_data, model_name='lightgbm'):
        """Predict fraud probability for new transactions"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        prediction = model.predict(transaction_data)
        probability = model.predict_proba(transaction_data)[:, 1]
        
        return prediction, probability
    
    def explain_prediction(self, transaction_data):
        """Explain model prediction using SHAP"""
        if self.explainer is None:
            raise ValueError("Model explainer not initialized. Train model first.")
        
        shap_values = self.explainer.shap_values(transaction_data)
        return shap_values
    
    def save_models(self, path='models/'):
        """Save trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        
        for name, model in self.models.items():
            joblib.dump(model, f'{path}/{name}_model.pkl')
        
        joblib.dump(self.explainer, f'{path}/shap_explainer.pkl')
    
    def load_models(self, path='models/'):
        """Load trained models"""
        for name in ['logistic_regression', 'random_forest', 'lightgbm']:
            self.models[name] = joblib.load(f'{path}/{name}_model.pkl')
        
        self.explainer = joblib.load(f'{path}/shap_explainer.pkl')