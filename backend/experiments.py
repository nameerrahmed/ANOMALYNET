"""Dataset validation, holdout evaluation, and official benchmark workflows."""

import csv
import io
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from isolation_forest_model import IsolationForestModel
from gradient_boosting_model import GradientBoostingModel
from one_class_svm_model import OneClassSVMModel
from preprocess import NetworkDataProcessor
from random_forest_model import RandomForestModel

SUPERVISED_MODELS = {
    "random_forest": RandomForestModel,
    "gradient_boosting": GradientBoostingModel,
}


def read_csv(source):
    try:
        frame = pd.read_csv(source)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Could not read the file as a UTF-8 CSV.") from exc
    if frame.empty:
        raise ValueError("The CSV must contain at least one traffic row.")
    return frame


def read_labeled_csv(source, *, require_split=False):
    frame = read_csv(source)
    return validate_labeled_data(frame, require_split=require_split)


def validate_labeled_data(frame, *, require_split=False):
    labels = frame.get("label")
    if labels is None or set(labels.unique()) != {0, 1}:
        raise ValueError("The label column must contain both 0 (normal) and 1 (attack), with no missing labels.")
    features, _ = NetworkDataProcessor.split_features_labels(frame)
    if features.empty:
        raise ValueError("Include at least one traffic feature in addition to the label.")
    if require_split and labels.value_counts().min() < 5:
        raise ValueError("Include at least five normal and five attack rows for the 80/20 split.")
    return frame


def classification_metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def labeled_training_sample(features, labels):
    if len(features) <= 20000:
        return features, labels
    sample, _, targets, _ = train_test_split(
        features, labels, train_size=20000, stratify=labels, random_state=42
    )
    if targets.nunique() == 1:
        # Rounding can omit an extremely rare class from a large stratified sample.
        rare = labels.loc[labels != targets.iloc[0]].sample(n=1, random_state=42)
        sample = pd.concat([sample.iloc[:-1], features.loc[rare.index]])
        targets = pd.concat([targets.iloc[:-1], rare])
    return sample, targets


def evaluate_scored_predictions(model, features, labels, name):
    started = perf_counter()
    predictions = model.predict(features)
    scores = model.score(features)
    return {
        **classification_metrics(labels, predictions),
        "model_name": name,
        "accuracy": float(accuracy_score(labels, predictions)),
        "training_time": model.training_time,
        "prediction_time": perf_counter() - started,
        "predictions": predictions.tolist(),
        "anomaly_scores": scores.tolist(),
    }


def train_uploaded_data(frame, model_type, contamination):
    processor = NetworkDataProcessor()
    features, labels = processor.split_features_labels(frame)
    train, test, train_labels, test_labels = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    if model_type == "one_class_svm":
        normal = train.loc[train_labels == 0]
        normal = normal.sample(n=min(5000, len(normal)), random_state=42)
        train, test = processor.fit_train_transform_test(normal, test)
        model = OneClassSVMModel(nu=contamination).train(train)
        metrics = evaluate_scored_predictions(model, test, test_labels, "One-Class SVM")
        return model, metrics, test_labels, processor

    if model_type in SUPERVISED_MODELS:
        train, train_labels = labeled_training_sample(train, train_labels)
        train, test = processor.fit_train_transform_test(train, test)
        model = SUPERVISED_MODELS[model_type]().train(train, train_labels)
        metrics = evaluate_scored_predictions(model, test, test_labels, model.name)
        return model, metrics, test_labels, processor

    train, test = processor.fit_train_transform_test(train, test)
    model = IsolationForestModel(contamination=contamination).train(train)
    return model, model.evaluate(test, test_labels), test_labels, processor


def scan_traffic(frame, model, processor, *, summarize=False, score_threshold=None):
    features = processor.transform(frame)
    if isinstance(model, IsolationForestModel):
        predictions, scores = model.predict(features)
    else:
        predictions = model.predict(features)
        scores = model.score(features)
    if score_threshold is not None:
        predictions = (scores <= score_threshold).astype(int)
    if summarize:
        return scan_statistics(frame, predictions, scores, model, processor)
    return ranked_alerts(frame, None, {"predictions": predictions, "anomaly_scores": scores})


def scan_uploaded_batch(frame, model_type="isolation_forest"):
    if len(frame) < 20:
        raise ValueError("Include at least 20 traffic rows so the detector can compare flows within the file.")
    features, _ = NetworkDataProcessor.split_features_labels(frame)
    identifiers = {"flow_id", "timestamp", "src_ip", "dst_ip", "source_ip", "destination_ip", "srcip", "dstip"}
    features = features.loc[:, [
        column for column in features
        if column.strip().lower() not in identifiers and features[column].nunique() > 1
    ]]
    if features.shape[1] == 0:
        raise ValueError("Include at least one traffic column with varying values, such as packet counts.")
    processor = NetworkDataProcessor()
    if model_type == "one_class_svm":
        reference = features.sample(n=min(5000, len(features)), random_state=42)
        train, values = processor.fit_train_transform_test(reference, features)
        model = OneClassSVMModel(nu=0.05).train(train)
        predictions, scores = model.predict(values), model.score(values)
        name = "One-Class SVM"
    else:
        values = processor.fit_transform(features)
        model = IsolationForestModel(contamination=0.05).train(values)
        predictions, scores = model.predict(values)
        name = "Isolation Forest"
    return {
        "model_name": name,
        "features": processor.feature_names,
        **scan_statistics(frame, predictions, scores, model, processor),
    }


def scan_statistics(frame, predictions, scores, model, processor):
    flagged = predictions == 1
    order = np.flatnonzero(flagged)
    order = order[np.argsort(scores[order], kind="stable")]
    protocol = frame["proto"].fillna("Unknown").astype(str) if "proto" in frame else None
    breakdown = (
        pd.DataFrame({"protocol": protocol, "flagged": flagged})
        .groupby("protocol", sort=False)["flagged"].agg(["size", "sum"])
        .sort_values(["sum", "size"], ascending=False)
    ) if protocol is not None else None
    comparisons = []
    fields = dict.fromkeys(["spkts", "sbytes", "dpkts", "dbytes", "dur", "rate", *processor.feature_names])
    for column in fields:
        if column not in frame or column in processor.label_encoders:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values.where(np.isfinite(values))
        alerted, other = values[flagged].dropna(), values[~flagged].dropna()
        training = processor.fill_values.get(column)
        numeric_training = isinstance(training, (int, float, np.number)) and np.isfinite(training)
        if numeric_training or not alerted.empty or not other.empty:
            comparisons.append({
                "field": column,
                "training_median": float(training) if numeric_training else None,
                "flagged_median": float(alerted.median()) if not alerted.empty else None,
                "unflagged_median": float(other.median()) if not other.empty else None,
            })
    return {
        "total_records": len(frame),
        "anomalies_detected": len(order),
        "anomaly_percentage": 100 * len(order) / len(frame),
        "protocols": [
            {"name": name, "total": int(total), "flagged": int(count)}
            for name, total, count in (
                breakdown.head(10).itertuples() if breakdown is not None else []
            )
        ],
        "protocol_count": len(breakdown) if breakdown is not None else 0,
        "comparisons": comparisons,
        "flagged_rows": (frame.iloc[order], scores[order], model, processor),
    }


def explain_alerts(page, scores, model, processor):
    if page.empty:
        return []
    features = processor.transform(page)
    reference = pd.DataFrame([processor.fill_values], columns=processor.feature_names)
    typical = processor.transform(reference)[0]
    best_changes = np.zeros(len(page))
    best_columns = np.full(len(page), -1, dtype=int)
    for index in range(features.shape[1]):
        changed = features.copy()
        changed[:, index] = typical[index]
        if isinstance(model, IsolationForestModel):
            new_scores = model.model.score_samples(changed)
        else:
            new_scores = model.score(changed)
        improvement = new_scores - scores
        better = improvement > best_changes + 1e-8
        best_changes[better] = improvement[better]
        best_columns[better] = index

    explanations = []
    for row, index in enumerate(best_columns):
        if index < 0:
            explanations.append(None)
            continue
        name = processor.feature_names[index]
        pair = pd.Series([page.iloc[row][name], processor.fill_values[name]])
        value, baseline = json.loads(pair.to_json(orient="values"))
        explanations.append({"feature": name, "value": value, "reference_value": baseline})
    return explanations


def scan_alert_page(rows, offset, limit):
    frame, scores, model, processor = rows
    page = frame.iloc[offset:offset + limit]
    page_scores = scores[offset:offset + limit]
    processor_fields = list(dict.fromkeys([
        "proto", "spkts", "sbytes", "dpkts", "dbytes", "dur", "rate", *processor.feature_names
    ]))
    identifiers = ("src_ip", "dst_ip", "src_port", "dst_port", "first_packet", "last_packet", "timestamp")
    fields = page.reindex(columns=list(dict.fromkeys([
        *processor_fields, *[field for field in identifiers if field in page]
    ])))
    explanations = explain_alerts(page, page_scores, model, processor)
    return [
        {"data_row": int(index) + 1, "anomaly_score": float(score), "traffic": values, "feature_signal": explanation}
        for index, score, values, explanation in zip(
            page.index, page_scores, json.loads(fields.to_json(orient="records")), explanations
        )
    ]


def export_scan_alerts(rows):
    frame, scores, model, processor = rows
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    used_names = set(frame.columns)
    metadata = []
    supervised = isinstance(model, tuple(SUPERVISED_MODELS.values()))
    score_name = "attack_probability" if supervised else "anomaly_score"
    for field in ("data_row", score_name, "strongest_feature", "feature_value", "training_reference"):
        name = f"scan_{field}"
        while name in used_names:
            name = "_" + name
        used_names.add(name)
        metadata.append(name)

    def csv_cell(value):
        if pd.isna(value):
            return ""
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    writer.writerow([*metadata, *(csv_cell(name) for name in frame.columns)])
    yield buffer.getvalue()
    for offset in range(0, len(frame), 50):
        buffer.seek(0)
        buffer.truncate(0)
        page = frame.iloc[offset:offset + 50]
        page_scores = scores[offset:offset + 50]
        signals = explain_alerts(page, page_scores, model, processor)
        for row, score, signal in zip(page.itertuples(index=True, name=None), page_scores, signals):
            index, *values = row
            details = signal or {}
            writer.writerow([
                int(index) + 1, float(-score if supervised else score), csv_cell(details.get("feature")),
                csv_cell(details.get("value")), csv_cell(details.get("reference_value")),
                *(csv_cell(value) for value in values),
            ])
        yield buffer.getvalue()


def fit_reference_classifier(path, model_type):
    frame = validate_labeled_data(path) if isinstance(path, pd.DataFrame) else read_labeled_csv(path)
    features, labels = NetworkDataProcessor.split_features_labels(frame)
    features, labels = labeled_training_sample(features, labels)
    processor = NetworkDataProcessor()
    model = SUPERVISED_MODELS[model_type]().train(processor.fit_transform(features), labels)
    return model, processor


def fit_scan_reference(source, model_type):
    if model_type in SUPERVISED_MODELS:
        return fit_reference_classifier(source, model_type)

    frame = source if isinstance(source, pd.DataFrame) else read_csv(source)
    features, _ = NetworkDataProcessor.split_features_labels(frame)
    if len(features) < 20 or not any(features.nunique() > 1):
        raise ValueError("Provide at least 20 reference rows and a traffic column with varying values.")
    # Use reference columns that contain observations.
    features = features.dropna(axis=1, how="all")
    processor = NetworkDataProcessor()
    if model_type == "one_class_svm":
        features = features.sample(n=min(5000, len(features)), random_state=42)
        model = OneClassSVMModel(nu=0.05).train(processor.fit_transform(features))
    else:
        model = IsolationForestModel(contamination=0.05).train(processor.fit_transform(features))
    return model, processor


def ranked_alerts(frame, labels, metrics):
    predictions = np.asarray(metrics["predictions"])
    scores = np.asarray(metrics["anomaly_scores"])
    flagged = np.flatnonzero(predictions == 1)
    ranked = flagged[np.argsort(scores[flagged], kind="stable")][:10]
    source_rows = (frame.index if labels is None else labels.index)[ranked]
    fields = ["proto", "spkts", "sbytes"]
    fields.extend(name for name in ("src_ip", "dst_ip", "first_packet") if name in frame)
    traffic = frame.loc[source_rows].reindex(columns=fields)
    details = json.loads(traffic.to_json(orient="records"))
    return {
        "total_records": len(predictions),
        "anomalies_detected": len(flagged),
        "anomaly_percentage": 100 * len(flagged) / len(predictions),
        "top_anomalies": [
            {
                "record_id": int(source_row),
                "data_row": int(source_row) + 1,
                "traffic": values,
                "anomaly_score": float(scores[position]),
                "predicted": "Anomaly",
                **({"actual": "Anomaly" if labels.iloc[position] == 1 else "Normal"} if labels is not None else {}),
            }
            for position, source_row, values in zip(ranked, source_rows, details)
        ],
    }


def compare_models(train_path, test_path):
    processor = NetworkDataProcessor()
    train, train_labels = processor.split_features_labels(read_labeled_csv(train_path))
    test, test_labels = processor.split_features_labels(read_labeled_csv(test_path))
    if set(train.columns) != set(test.columns):
        raise ValueError("The official training and testing files must have matching feature columns.")

    normal = train.loc[train_labels == 0]
    sample = normal.sample(n=min(5000, len(normal)), random_state=42)
    train_features, test_features = processor.fit_train_transform_test(sample, test)
    forest = IsolationForestModel(contamination=0.05).train(train_features)
    forest_predictions, _ = forest.predict(test_features)
    svm = OneClassSVMModel(nu=0.05).train(train_features)
    svm_predictions = svm.predict(test_features)

    models = [
        {"name": name, "training": "Normal only", **classification_metrics(test_labels, predictions)}
        for name, predictions in (
            ("Isolation Forest", forest_predictions),
            ("One-Class SVM", svm_predictions),
        )
    ]

    # Keep the two supervised models on the same labeled training sample.
    labeled, labeled_targets = labeled_training_sample(train, train_labels)
    processor = NetworkDataProcessor()
    labeled_features, labeled_test = processor.fit_train_transform_test(labeled, test)
    for model_class in SUPERVISED_MODELS.values():
        classifier = model_class().train(labeled_features, labeled_targets)
        models.append({
            "name": classifier.name,
            "training": "Normal and attack",
            **classification_metrics(test_labels, classifier.predict(labeled_test)),
        })
    return {
        "training_records": len(sample),
        "supervised_training_records": len(labeled),
        "test_records": len(test),
        "models": models,
    }
