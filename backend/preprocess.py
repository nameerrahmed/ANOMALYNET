"""
Data Preprocessing Module for ANOMALYNET
Loads, cleans, and prepares network traffic data for anomaly detection
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from pathlib import Path

class NetworkDataProcessor:
    """
    Handles all data preprocessing for network traffic anomaly detection
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.fill_values = {}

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

    def handle_missing_values(self, df, fit=True):
        """
        Handle missing values in the dataset

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with missing values handled
        """
        print("Handling missing values...")

        if fit:
            self.fill_values = {}
            for col in df.columns:
                values = df[col].dropna()
                if pd.api.types.is_numeric_dtype(df[col]):
                    self.fill_values[col] = values.median() if len(values) else 0
                else:
                    self.fill_values[col] = values.mode().iloc[0] if len(values) else "missing"
        df = df.fillna(self.fill_values)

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
        df = df.copy()
        if fit:
            categorical = df.select_dtypes(include=['object', 'string', 'category'])
            self.label_encoders = {
                col: LabelEncoder().fit(categorical[col].astype(str))
                for col in categorical.columns if col != 'label'
            }
        for col, encoder in self.label_encoders.items():
            values = df[col].astype(str)
            # Use the first fitted category as the fallback for unseen values.
            df[col] = encoder.transform(values.where(values.isin(encoder.classes_), encoder.classes_[0]))

        print(f"✓ Encoded {len(self.label_encoders)} categorical columns")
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

    @staticmethod
    def split_features_labels(df):
        """
        Split DataFrame into features (X) and labels (y)

        Args:
            df: Input DataFrame

        Returns:
            X (features), y (labels)
        """
        identifiers = {
            'id', 'label', 'attack_cat', 'flow_id', 'timestamp', 'end_timestamp',
            'src_ip', 'dst_ip', 'src_port', 'dst_port', 'first_packet', 'last_packet',
            'source_ip', 'destination_ip', 'srcip', 'dstip',
        }
        columns = [column for column in df if column.strip().lower() in identifiers]
        return df.drop(columns=columns), df.get('label')

    def fit_train_transform_test(self, train, test):
        """Fit preprocessing on train and apply the same transformations to test."""
        return self.fit_transform(train), self.transform(test)

    def fit_transform(self, train):
        train = self.encode_categorical(self.handle_missing_values(train))
        self.feature_names = list(train.columns)
        return self.scaler.fit_transform(train)

    def transform(self, features):
        missing = [column for column in self.feature_names if column not in features.columns]
        if missing:
            raise ValueError(f"Missing model columns: {', '.join(missing)}.")
        features = features.loc[:, self.feature_names].copy()
        for column in self.feature_names:
            if column not in self.label_encoders:
                try:
                    features[column] = pd.to_numeric(features[column])
                except ValueError as exc:
                    raise ValueError(f"Column '{column}' must contain numeric values.") from exc
        features = self.encode_categorical(self.handle_missing_values(features, fit=False), fit=False)
        return self.scaler.transform(features)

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

        train_values, test_values = self.fit_train_transform_test(X_train, X_test)
        X_train_scaled = pd.DataFrame(train_values, columns=self.feature_names)
        X_test_scaled = pd.DataFrame(test_values, columns=self.feature_names)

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
                'fill_values': self.fill_values,
                'label_encoders': self.label_encoders,
                'feature_names': self.feature_names
            }, f)
        print(f"✓ Saved preprocessor to {filepath}")

    def load_preprocessor(self, filepath='preprocessor.pkl'):
        """Load a previously fitted preprocessor"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.fill_values = data.get('fill_values', {})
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
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "sample_network_traffic.csv"

    if not data_path.is_file():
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
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    processor.save_preprocessor(models_dir / "preprocessor.pkl")

    print("Sample of preprocessed training data:")
    print(X_train.head())

    if y_train is not None:
        print("\nLabel distribution in training set:")
        print(y_train.value_counts())


if __name__ == "__main__":
    main()
