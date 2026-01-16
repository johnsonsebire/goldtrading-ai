"""
ML Model Training Module
Train machine learning models for trade prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Dict, Tuple, List
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class MLTrainer:
    """Train and evaluate ML models for trading signals"""
    
    def __init__(self, model_dir: str = "models"):
        """
        Initialize ML trainer
        
        Args:
            model_dir: Directory to save trained models
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.models = {}
        self.feature_importance = {}
        
    def prepare_features_labels(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and labels for training
        
        Args:
            df: DataFrame with features and labels
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        # Exclude non-feature columns
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'label', 'confidence']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].values
        y = df['label'].values
        
        print(f"Features shape: {X.shape}")
        print(f"Labels shape: {y.shape}")
        print(f"Number of features: {len(feature_cols)}")
        
        return X, y, feature_cols
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray,
                      feature_names: List[str],
                      optimize: bool = False) -> xgb.XGBClassifier:
        """
        Train XGBoost classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
            optimize: Whether to perform hyperparameter optimization
            
        Returns:
            Trained XGBoost model
        """
        print("\n" + "="*60)
        print("Training XGBoost Classifier")
        print("="*60)
        
        if optimize:
            print("Performing hyperparameter optimization...")
            param_grid = {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.05, 0.1],
                'n_estimators': [100, 200, 300],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
            
            model = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
            grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters optimized for trading
            model = xgb.XGBClassifier(
                max_depth=5,
                learning_rate=0.05,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='mlogloss',
                early_stopping_rounds=20
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        
        # Evaluate
        train_acc = model.score(X_train, y_train)
        val_acc = model.score(X_val, y_val)
        
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Validation accuracy: {val_acc:.4f}")
        
        # Predictions
        y_pred = model.predict(X_val)
        
        print("\nClassification Report (Validation):")
        print(classification_report(y_val, y_pred, target_names=['Short', 'Hold', 'Long']))
        
        # Feature importance
        importance_dict = dict(zip(feature_names, model.feature_importances_))
        self.feature_importance['xgboost'] = importance_dict
        
        # Print top 10 features
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        print("\nTop 10 Most Important Features:")
        for i, (feature, importance) in enumerate(sorted_features[:10], 1):
            print(f"{i}. {feature}: {importance:.4f}")
        
        self.models['xgboost'] = model
        return model
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           feature_names: List[str],
                           optimize: bool = False) -> RandomForestClassifier:
        """
        Train Random Forest classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: List of feature names
            optimize: Whether to perform hyperparameter optimization
            
        Returns:
            Trained Random Forest model
        """
        print("\n" + "="*60)
        print("Training Random Forest Classifier")
        print("="*60)
        
        if optimize:
            print("Performing hyperparameter optimization...")
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            model = RandomForestClassifier(random_state=42)
            grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
        else:
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            
            model.fit(X_train, y_train)
        
        # Evaluate
        train_acc = model.score(X_train, y_train)
        val_acc = model.score(X_val, y_val)
        
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Validation accuracy: {val_acc:.4f}")
        
        # Predictions
        y_pred = model.predict(X_val)
        
        print("\nClassification Report (Validation):")
        print(classification_report(y_val, y_pred, target_names=['Short', 'Hold', 'Long']))
        
        # Feature importance
        importance_dict = dict(zip(feature_names, model.feature_importances_))
        self.feature_importance['random_forest'] = importance_dict
        
        # Print top 10 features
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        print("\nTop 10 Most Important Features:")
        for i, (feature, importance) in enumerate(sorted_features[:10], 1):
            print(f"{i}. {feature}: {importance:.4f}")
        
        self.models['random_forest'] = model
        return model
    
    def get_prediction_with_confidence(self, model, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get predictions with confidence scores
        
        Args:
            model: Trained model
            X: Features
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Confidence is the max probability for each prediction
        confidence_scores = np.max(probabilities, axis=1) * 100
        
        return predictions, confidence_scores
    
    def evaluate_on_test(self, model, X_test: np.ndarray, y_test: np.ndarray,
                        model_name: str = "Model") -> Dict:
        """
        Evaluate model on test set
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "="*60)
        print(f"Evaluating {model_name} on Test Set")
        print("="*60)
        
        y_pred, confidence = self.get_prediction_with_confidence(model, X_test)
        
        # Overall metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Per-class metrics
        precision = precision_score(y_test, y_pred, average=None, zero_division=0)
        recall = recall_score(y_test, y_pred, average=None, zero_division=0)
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print(f"Mean Confidence: {confidence.mean():.2f}%")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Short', 'Hold', 'Long']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Calculate trading-specific metrics
        trading_signals = y_pred[y_pred != 1]  # Only Long/Short signals (exclude Hold=1)
        trading_confidence = confidence[y_pred != 1]
        
        print(f"\nTrading Statistics:")
        print(f"  Total signals: {len(trading_signals)}")
        print(f"  Long signals: {np.sum(y_pred == 2)}")
        print(f"  Short signals: {np.sum(y_pred == 0)}")
        if len(trading_confidence) > 0:
            print(f"  Avg confidence (trading signals): {trading_confidence.mean():.2f}%")
        else:
            print(f"  Avg confidence (trading signals): N/A")
        
        # Get feature importance if available
        top_features = []
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(range(len(model.feature_importances_)), model.feature_importances_))
            sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:20]
            top_features = [(f"feature_{i}", float(imp)) for i, imp in sorted_features]
        
        metrics = {
            'accuracy': float(accuracy),
            'precision_short': float(precision[0]) if len(precision) > 0 else 0.0,
            'precision_hold': float(precision[1]) if len(precision) > 1 else 0.0,
            'precision_long': float(precision[2]) if len(precision) > 2 else 0.0,
            'recall_short': float(recall[0]) if len(recall) > 0 else 0.0,
            'recall_hold': float(recall[1]) if len(recall) > 1 else 0.0,
            'recall_long': float(recall[2]) if len(recall) > 2 else 0.0,
            'mean_confidence': float(confidence.mean()),
            'total_signals': int(len(y_pred)),
            'long_signals': int(np.sum(y_pred == 2)),
            'short_signals': int(np.sum(y_pred == 0)),
            'hold_signals': int(np.sum(y_pred == 1)),
            'top_features': top_features
        }
        
        return metrics
    
    def save_model(self, model, model_name: str, metadata: Dict = None):
        """
        Save trained model to disk
        
        Args:
            model: Trained model
            model_name: Name for the model file
            metadata: Additional metadata to save
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = self.model_dir / f"{model_name}_{timestamp}.joblib"
        
        # Save model
        joblib.dump(model, model_path)
        print(f"\nModel saved to: {model_path}")
        
        # Save metadata
        if metadata:
            metadata_path = self.model_dir / f"{model_name}_{timestamp}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Metadata saved to: {metadata_path}")
        
        # Save feature importance
        if model_name in self.feature_importance:
            importance_path = self.model_dir / f"{model_name}_{timestamp}_features.json"
            with open(importance_path, 'w') as f:
                json.dump(self.feature_importance[model_name], f, indent=2)
            print(f"Feature importance saved to: {importance_path}")
    
    def load_model(self, model_path: str):
        """
        Load trained model from disk
        
        Args:
            model_path: Path to model file
            
        Returns:
            Loaded model
        """
        model = joblib.load(model_path)
        print(f"Model loaded from: {model_path}")
        return model


def main():
    """Example training pipeline"""
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    
    print("="*60)
    print("XAU/USD ML Training Pipeline")
    print("="*60)
    
    # Load data
    loader = DataLoader()
    df = loader.load_timeframe('15m', start_date='2023-01-01')
    
    # Generate features
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    df = engineer.create_labels(df, lookahead_bars=10, profit_threshold=0.15)
    
    # Train/val/test split
    train_df, val_df, test_df = loader.train_test_split(df, train_ratio=0.7, validation_ratio=0.15)
    
    # Prepare data
    trainer = MLTrainer()
    X_train, y_train, feature_names = trainer.prepare_features_labels(train_df)
    X_val, y_val, _ = trainer.prepare_features_labels(val_df)
    X_test, y_test, _ = trainer.prepare_features_labels(test_df)
    
    # Train XGBoost
    xgb_model = trainer.train_xgboost(X_train, y_train, X_val, y_val, feature_names)
    xgb_metrics = trainer.evaluate_on_test(xgb_model, X_test, y_test, "XGBoost")
    
    # Train Random Forest
    rf_model = trainer.train_random_forest(X_train, y_train, X_val, y_val, feature_names)
    rf_metrics = trainer.evaluate_on_test(rf_model, X_test, y_test, "Random Forest")
    
    # Save models
    trainer.save_model(xgb_model, "xgboost", metadata=xgb_metrics)
    trainer.save_model(rf_model, "random_forest", metadata=rf_metrics)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
