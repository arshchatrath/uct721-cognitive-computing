"""Classify emotions from EEG features."""


def main():
    # Load the EEG data
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay, accuracy_score, classification_report,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    from pathlib import Path
    from zipfile import ZipFile
    import os
    import requests

    CACHE = Path(os.environ.get('UCT721_DATA', Path.cwd()))
    CACHE.mkdir(parents=True, exist_ok=True)

    def download(url, filename):
        """Cache a public download and publish it only after the transfer completes."""
        path = CACHE / filename
        if not path.exists():
            partial = path.with_suffix(path.suffix + '.part')
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with partial.open('wb') as target:
                    for block in response.iter_content(1024 * 1024):
                        target.write(block)
            partial.replace(path)
        return path

    def load_csv(filename, archive, dataset):
        candidates = [Path(filename), CACHE / filename, Path('/kaggle/input') / dataset.split('/')[-1] / filename]
        for candidate in candidates:
            if candidate.is_file():
                return pd.read_csv(candidate)
        kaggle = 'https://www.kaggle.com/api/v1/datasets/download/'
        with ZipFile(download(kaggle + dataset, archive)) as bundle:
            member = next(name for name in bundle.namelist() if Path(name).name == filename)
            with bundle.open(member) as stream:
                return pd.read_csv(stream)

    SEED = 42
    data = load_csv('emotions.csv', 'eeg1.zip', 'birdy654/eeg-brainwave-dataset-feeling-emotions')
    data.columns = data.columns.str.strip().str.lstrip('#').str.strip()
    data = data.dropna(subset=['label']).drop_duplicates().reset_index(drop=True)
    y = data['label'].str.strip().str.title()
    X = data.drop(columns='label').apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    display(y.value_counts().rename('windows').to_frame())
    print(f'{len(y):,} windows, {X.shape[1]:,} EEG features')

    # Train and compare the models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    def preprocess(*steps):
        return make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(), *steps)

    models = {
        'Random forest': preprocess(RandomForestClassifier(n_estimators=160, n_jobs=4, random_state=SEED)),
        'Gaussian naive Bayes': preprocess(StandardScaler(), SelectPercentile(f_classif, percentile=10), GaussianNB()),
        'Logistic regression': preprocess(StandardScaler(), LogisticRegression(max_iter=2000)),
        'RBF SVM': preprocess(StandardScaler(), SVC(kernel='rbf')),
        'K-nearest neighbors': preprocess(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights='distance')),
        'Majority baseline': DummyClassifier(strategy='most_frequent'),
    }

    predictions, scores = {}, []
    with threadpool_limits(limits=4):
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            predictions[name] = pred
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_test, pred, average='macro', zero_division=0
            )
            scores.append([name, accuracy_score(y_test, pred), precision, recall, f1])
    comparison = pd.DataFrame(scores, columns=['Model', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'])
    comparison = comparison.sort_values('Macro F1', ascending=False).reset_index(drop=True)
    display(comparison.round(4))

    # See which emotions were confused
    best = comparison.iloc[0]
    baseline = comparison.set_index('Model').loc['Majority baseline', 'Macro F1']
    pred = predictions[best['Model']]
    labels = sorted(y.unique())
    report = pd.DataFrame(classification_report(
        y_test, pred, labels=labels, output_dict=True, zero_division=0
    )).T.loc[labels]
    display(report.round(3))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, cmap='Blues', colorbar=False)
    plt.title(best['Model'] + ' — held-out EEG windows')
    plt.tight_layout()
    plt.show()

    weakest = report['recall'].idxmin()
    print(f"{best['Model']} led this split with macro F1 {best['Macro F1']:.3f}, "
          f"{best['Macro F1'] - baseline:.3f} above the majority baseline.")
    print(f"{weakest} had the lowest recall for that model ({report.loc[weakest, 'recall']:.3f}).")


if __name__ == "__main__":
    main()
