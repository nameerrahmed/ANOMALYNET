"""
Data Preprocessing Module for ANOMALYNET
Loads, cleans, and prepares network traffic data for anomaly detection
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import os

class NetworkDataProcessor:
    """
    Handles all data preprocessing for network traffic anomaly detection
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None

    def load_data(self, filepath):
        """
        Load network traffic CSV file

        Args:
            filepath: Path to CSV file

        Returns:
            DataFrame with loaded data
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"✓ Loaded {len(df)} records with {len(df.columns)} columns")
        return df

    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with missing values handled
        """
        print("Handling missing values...")

        # Fill numeric columns with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)

        # Fill categorical columns with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)

        print(f"✓ Handled missing values")
        return df

    def encode_categorical(self, df, fit=True):
        """
        Encode categorical features to numeric

        Args:
            df: Input DataFrame
            fit: Whether to fit new encoders (True for training, False for testing)

        Returns:
            DataFrame with encoded features
        """
        print("Encoding categorical features...")
        categorical_cols = df.select_dtypes(include=['object']).columns

        # Exclude 'label' column if it exists
        categorical_cols = [col for col in categorical_cols if col != 'label']

        for col in categorical_cols:
            if fit:
                # Create and fit new encoder
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                # Use existing encoder
                if col in self.label_encoders:
                    # Handle unseen categories by mapping to most common class
                    le = self.label_encoders[col]
                    most_common = le.classes_[0]  # Use first class as default
                    df[col] = df[col].astype(str).apply(
                        lambda x: x if x in le.classes_ else most_common
                    )
                    df[col] = le.transform(df[col])

        print(f"✓ Encoded {len(categorical_cols)} categorical columns")
        return df

    def normalize_features(self, df, fit=True):
        """
        Normalize numeric features using StandardScaler

        Args:
            df: Input DataFrame
            fit: Whether to fit new scaler (True for training, False for testing)

        Returns:
            DataFrame with normalized features
        """
        print("Normalizing features...")

        # Get feature columns (exclude 'id' and 'label' if present)
        feature_cols = [col for col in df.columns if col not in ['id', 'label']]

        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
            self.feature_names = feature_cols
        else:
            df[feature_cols] = self.scaler.transform(df[feature_cols])

        print(f"✓ Normalized {len(feature_cols)} features")
        return df

    def split_features_labels(self, df):
        """
        Split DataFrame into features (X) and labels (y)

        Args:
            df: Input DataFrame

        Returns:
            X (features), y (labels)
        """
        if 'label' in df.columns:
            X = df.drop(['label'], axis=1)
            if 'id' in X.columns:
                X = X.drop(['id'], axis=1)
            y = df['label']
            return X, y
        else:
            # No labels (real-world unlabeled data)
            X = df.copy()
            if 'id' in X.columns:
                X = X.drop(['id'], axis=1)
            return X, None

    def preprocess_pipeline(self, filepath, test_size=0.2, random_state=42):
        """
        Complete preprocessing pipeline

        Args:
            filepath: Path to CSV file
            test_size: Proportion of data for testing (default 0.2 = 20%)
            random_state: Random seed for reproducibility

        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n" + "="*60)
        print("ANOMALYNET Data Preprocessing Pipeline")
        print("="*60)

        # Load data
        df = self.load_data(filepath)

        # Handle missing values
        df = self.handle_missing_values(df)

        # Encode categorical features
        df = self.encode_categorical(df, fit=True)

        # Split features and labels before normalization
        X, y = self.split_features_labels(df)

        # Split into train/test
        if y is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            print(f"\n✓ Split data: {len(X_train)} training, {len(X_test)} testing")
        else:
            # No labels - use all data for training, create empty test set
            X_train, X_test = train_test_split(
                X, test_size=test_size, random_state=random_state
            )
            y_train, y_test = None, None
            print(f"\n✓ Split data (unlabeled): {len(X_train)} training, {len(X_test)} testing")

        # Normalize features (fit on training, transform both)
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns
        )

        self.feature_names = list(X_train.columns)

        print("\n" + "="*60)
        print(f"Preprocessing Complete!")
        print(f"Training set: {X_train_scaled.shape}")
        print(f"Testing set: {X_test_scaled.shape}")
        if y_train is not None:
            print(f"Normal traffic: {(y_train == 0).sum()}")
            print(f"Anomalies: {(y_train == 1).sum()}")
        print("="*60 + "\n")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def save_preprocessor(self, filepath='preprocessor.pkl'):
        """Save the fitted preprocessor (scaler and encoders)"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_names': self.feature_names
            }, f)
        print(f"✓ Saved preprocessor to {filepath}")

    def load_preprocessor(self, filepath='preprocessor.pkl'):
        """Load a previously fitted preprocessor"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.label_encoders = data['label_encoders']
            self.feature_names = data['feature_names']
        print(f"✓ Loaded preprocessor from {filepath}")


def main():
    """
    Test the preprocessing pipeline with sample data
    """
    # Initialize processor
    processor = NetworkDataProcessor()

    # Path to sample data
    data_path = "../data/sample_network_traffic.csv"

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Please run generate_sample_data.py first")
        return

    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test = processor.preprocess_pipeline(
        filepath=data_path,
        test_size=0.2,
        random_state=42
    )

    # Save preprocessor
    processor.save_preprocessor('../models/preprocessor.pkl')

    print("Sample of preprocessed training data:")
    print(X_train.head())

    if y_train is not None:
        print("\nLabel distribution in training set:")
        print(y_train.value_counts())


if __name__ == "__main__":
    main()
