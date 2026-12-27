"""All machine-learning models of AnomalyNet. Every model has its own file.

Learn from NORMAL traffic only (unsupervised: they flag whatever looks different)
    isolation_forest.py          Isolation Forest
    local_outlier_factor.py      Local Outlier Factor
    one_class_svm.py             One-Class SVM
    z_score.py                   Z-score baseline
    autoencoder.py               Autoencoder
    variational_autoencoder.py   Variational Autoencoder (PyTorch)
    deep_svdd.py                 Deep SVDD (PyTorch)

Learn from normal traffic AND labeled attacks (supervised)
    random_forest.py             Random Forest
    logistic_regression.py       Logistic Regression
    neural_network.py            Neural Network (PyTorch)

Uses other models
    combined.py                  Combined, the default: the loudest of several models decides

Helpers, not detectors that you can choose
    attack_type_classifier.py    names the attack type of an alert ("Looks like: Port scan")
    pretrained_bert.py           pretrained BERT from Hugging Face, the "second opinion"

model_list.py                    the list of all models that the rest of the program uses
shared/                          code that several models need (scaling, scores, PyTorch training)

To add a model: copy one of the files above, change it, and add its INFO to model_list.py.
"""
