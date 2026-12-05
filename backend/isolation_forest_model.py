"""
Isolation Forest Anomaly Detection Model for ANOMALYNET
Implements unsupervised anomaly detection using scikit-learn's IsolationForest
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import pickle
import time


class IsolationForestModel:
    """
    Isolation Forest anomaly detection model

    How it works:
    - Isolates anomalies by randomly partitioning the data
    - Anomalies are easier to isolate (fewer splits needed)
    - Normal points blend together (more splits needed)
    """

    def __init__(self, contamination=0.05, random_state=42):
        """
        Initialize Isolation Forest model

        Args:
            contamination: Expected proportion of anomalies (default 5%)
            random_state: Random seed for reproducibility
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            max_samples='auto',
            verbose=0
        )
        self.contamination = contamination
        self.trained = False
        self.training_time = None
        self.prediction_time = None

    def train(self, X_train):
        """
        Train the Isolation Forest model

        Args:
            X_train: Training features (pandas DataFrame or numpy array)

        Returns:
            self
        """
        print("\n" + "="*60)
        print("Training Isolation Forest Model")
        print("="*60)
        print(f"Training samples: {len(X_train)}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Expected contamination: {self.contamination*100}%")

        start_time = time.time()
        self.model.fit(X_train)
        self.training_time = time.time() - start_time

        self.trained = True
        print(f"✓ Training completed in {self.training_time:.2f} seconds")
        print("="*60 + "\n")

        return self

    def predict(self, X_test):
        """
        Predict anomalies on test data

        Args:
            X_test: Test features

        Returns:
            predictions: Array of predictions (1 = normal, -1 = anomaly)
            scores: Anomaly scores (more negative = more anomalous)
        """
        if not self.trained:
            raise Exception("Model not trained yet! Call train() first.")

        print("Running predictions...")
        start_time = time.time()

        # Get predictions (-1 = anomaly, 1 = normal)
        predictions = self.model.predict(X_test)

        # Get anomaly scores (more negative = more anomalous)
        scores = self.model.score_samples(X_test)

        self.prediction_time = time.time() - start_time

        # Convert to binary (0 = normal, 1 = anomaly)
        binary_predictions = np.where(predictions == -1, 1, 0)

        anomaly_count = (binary_predictions == 1).sum()
        print(f"✓ Predictions completed in {self.prediction_time:.2f} seconds")
        print(f"✓ Detected {anomaly_count} anomalies out of {len(X_test)} records")

        return binary_predictions, scores

    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance on labeled test data

        Args:
            X_test: Test features
            y_test: True labels (0 = normal, 1 = anomaly)

        Returns:
            Dictionary containing evaluation metrics
        """
        if y_test is None:
            print("⚠ No labels provided - cannot calculate accuracy metrics")
            return None

        print("\n" + "="*60)
        print("Model Evaluation")
        print("="*60)

        # Get predictions
        predictions, scores = self.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        cm = confusion_matrix(y_test, predictions)

        # Print results
        print(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")

        print("\nConfusion Matrix:")
        print("                 Predicted")
        print("                 Normal  Anomaly")
        print(f"Actual Normal    {cm[0][0]:6d}  {cm[0][1]:7d}")
        print(f"Actual Anomaly   {cm[1][0]:6d}  {cm[1][1]:7d}")

        print("\nDetailed Classification Report:")
        print(classification_report(
            y_test, predictions,
            target_names=['Normal', 'Anomaly'],
            zero_division=0
        ))

        print("="*60 + "\n")

        # Return metrics as dictionary
        metrics = {
            'model_name': 'Isolation Forest',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'training_time': self.training_time,
            'prediction_time': self.prediction_time,
            'predictions': predictions.tolist(),
            'anomaly_scores': scores.tolist()
        }

        return metrics

    def get_top_anomalies(self, X_test, scores, n=10):
        """
        Get the top N most anomalous records

        Args:
            X_test: Test features
            scores: Anomaly scores from predict()
            n: Number of top anomalies to return

        Returns:
            DataFrame with top anomalies
        """
        # Create dataframe with scores
        df = X_test.copy()
        df['anomaly_score'] = scores

        # Sort by score (most negative = most anomalous)
        top_anomalies = df.nsmallest(n, 'anomaly_score')

        return top_anomalies

    def save_model(self, filepath='isolation_forest.pkl'):
        """Save trained model to file"""
        if not self.trained:
            raise Exception("Cannot save untrained model!")

        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {filepath}")

    def load_model(self, filepath='isolation_forest.pkl'):
        """Load trained model from file"""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.trained = True
        print(f"✓ Model loaded from {filepath}")


def main():
    """
    Test the Isolation Forest model with preprocessed data
    """
    # Import preprocessing
    from preprocess import NetworkDataProcessor

    print("\n" + "="*60)
    print("ANOMALYNET - Isolation Forest Demo")
    print("="*60 + "\n")

    # Use absolute path to avoid issues with working directory
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Load TRAINING data (full set, no split)
    print("Loading TRAINING dataset...")
    training_path = os.path.join(script_dir, '..', 'data', 'UNSW_NB15_training-set.csv')
    processor = NetworkDataProcessor()
    df_train = processor.load_data(training_path)
    df_train = processor.handle_missing_values(df_train)
    df_train = processor.encode_categorical(df_train, fit=True)
    X_train, y_train = processor.split_features_labels(df_train)

    # Normalize training data
    import pandas as pd
    X_train_scaled = processor.scaler.fit_transform(X_train)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    processor.feature_names = list(X_train.columns)

    print(f"\nTraining set: {X_train_scaled.shape}")
    if y_train is not None:
        print(f"Normal traffic: {(y_train == 0).sum()}")
        print(f"Anomalies: {(y_train == 1).sum()}")

    # Load TESTING data (separate file)
    print("\nLoading TESTING dataset...")
    testing_path = os.path.join(script_dir, '..', 'data', 'UNSW_NB15_testing-set.csv')
    df_test = processor.load_data(testing_path)
    df_test = processor.handle_missing_values(df_test)
    df_test = processor.encode_categorical(df_test, fit=False)  # Use fitted encoders
    X_test, y_test = processor.split_features_labels(df_test)

    # Normalize testing data (use fitted scaler)
    X_test_scaled = processor.scaler.transform(X_test)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    print(f"\nTesting set: {X_test_scaled.shape}")
    if y_test is not None:
        print(f"Normal traffic: {(y_test == 0).sum()}")
        print(f"Anomalies: {(y_test == 1).sum()}")

    print("="*60 + "\n")

    # Initialize and train model on FULL training set
    # Use 0.05 contamination (5% expected anomalies - realistic for production)
    model = IsolationForestModel(contamination=0.05)
    model.train(X_train_scaled)

    # Rename variables for consistency with rest of code
    X_train = X_train_scaled
    X_test = X_test_scaled

    # Evaluate on test set
    metrics = model.evaluate(X_test, y_test)

    # Get predictions and scores
    predictions, scores = model.predict(X_test)

    # Show top 5 most anomalous records
    print("\nTop 5 Most Anomalous Records:")
    print("="*60)
    top_anomalies = model.get_top_anomalies(X_test, scores, n=5)
    print(top_anomalies)

    # Save model
    models_dir = os.path.join(script_dir, '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    model.save_model(os.path.join(models_dir, 'isolation_forest.pkl'))

    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
