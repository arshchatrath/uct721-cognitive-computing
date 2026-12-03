"""Compare speech emotion models on unseen actors."""


def main():
    # Load the recordings and split by speaker
    from io import BytesIO

    from IPython.display import display
    import librosa
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import soundfile as sf
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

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

    SEED = 42
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classes = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    SR = 16000
    N_MELS = 64
    HOP = 320
    FRAMES = 200
    URL = 'https://zenodo.org/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip?download=1'
    archive = download(URL, 'ravdess.zip')
    with ZipFile(archive) as bundle:
        members = [name for name in sorted(bundle.namelist()) if name.lower().endswith('.wav')]
    code = np.asarray([[int(p) for p in Path(name).stem.split('-')] for name in members])
    assert code.shape == (1440, 7)
    assert np.all(code[:, :2] == [3, 1])  # Audio-only speech.
    labels = code[:, 2] - 1
    speakers = code[:, -1]
    rng = np.random.default_rng(SEED)
    partitions = [[], [], []]
    for parity in (0, 1):
        actors = np.unique(speakers[speakers % 2 == parity])
        rng.shuffle(actors)
        for bucket, group in zip(partitions, np.split(actors, [8, 10])):
            bucket.extend(group)
    train, val, test = [np.flatnonzero(np.isin(speakers, subset)) for subset in partitions]
    assert set(speakers[train]).isdisjoint(speakers[val]) and set(speakers[test]).isdisjoint(speakers[train])
    assert set(speakers[test]).isdisjoint(speakers[val])
    display(pd.DataFrame({
        'Split': ['Train', 'Validation', 'Test'],
        'Actors': [', '.join(map(str, sorted(group))) for group in partitions],
        'Recordings': [len(train), len(val), len(test)],
    }))

    # Turn the sound into features
    def features(y, rate):
        if rate != SR:
            y = librosa.resample(y, orig_sr=rate, target_sr=SR)
        y, _ = librosa.effects.trim(y, top_db=32)
        y = y[:HOP * FRAMES]
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=640, hop_length=HOP,
                                            n_mels=N_MELS, fmin=50, fmax=7600)
        mel = librosa.power_to_db(mel, ref=np.max, top_db=80).astype(np.float32)
        mfcc = librosa.feature.mfcc(S=mel, n_mfcc=20)
        extras = [
            librosa.feature.rms(y=y, frame_length=640, hop_length=HOP),
            librosa.feature.zero_crossing_rate(y, frame_length=640, hop_length=HOP),
            librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=640, hop_length=HOP) / SR,
        ]
        per_frame = np.vstack([mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2), *extras])
        summary = np.concatenate([per_frame.mean(axis=1), per_frame.std(axis=1)])
        return mel[:, :FRAMES], summary

    feature_file = CACHE / 'ravdess-mel64-mfcc-v1.npz'
    if feature_file.is_file():
        with np.load(feature_file) as saved:
            raw_mel, lengths, mfcc_stats = saved['mel'], saved['lengths'], saved['mfcc']
    else:
        raw_mel = np.zeros((len(members), N_MELS, FRAMES), dtype=np.float32)
        lengths, summaries = [], []
        with ZipFile(archive) as bundle:
            for i, name in enumerate(members):
                waveform, rate = sf.read(BytesIO(bundle.read(name)), dtype='float32')
                if waveform.ndim > 1:
                    waveform = waveform.mean(axis=1)
                mel, summary = features(waveform, rate)
                raw_mel[i, :, :mel.shape[1]] = mel
                lengths.append(mel.shape[1])
                summaries.append(summary)
        lengths, mfcc_stats = np.asarray(lengths), np.stack(summaries)
        partial = feature_file.with_suffix('.tmp.npz')
        np.savez_compressed(partial, mel=raw_mel, lengths=lengths, mfcc=mfcc_stats)
        partial.replace(feature_file)

    active = np.arange(FRAMES)[None, :] < lengths[:, None]
    training_frames = raw_mel[train].transpose(0, 2, 1)[active[train]]
    mean, std = training_frames.mean(axis=0), training_frames.std(axis=0)
    normalized = (raw_mel - mean[None, :, None]) / (std[None, :, None] + 1e-6)
    normalized *= active[:, None, :]
    mel_tensor = torch.as_tensor(normalized[:, None, :, :], dtype=torch.float32)

    idx = train[0]
    fig, ax = plt.subplots(figsize=(8, 3))
    image = ax.imshow(raw_mel[idx, :, :lengths[idx]], origin='lower', aspect='auto', cmap='magma',
                      extent=[0, lengths[idx] * HOP / SR, 0, N_MELS])
    ax.set(xlabel='Time (seconds)', ylabel='Mel band', title=f'Example training clip — {classes[labels[idx]]}')
    fig.colorbar(image, ax=ax, label='dB relative to peak')
    fig.tight_layout()
    plt.show()

    # Train the three models
    def compare_predictions(y_true, predictions, class_names):
        rows = []
        labels = np.arange(len(class_names))
        for name, pred in predictions.items():
            p, r, f1, _ = precision_recall_fscore_support(
                y_true, pred, labels=labels, average='macro', zero_division=0
            )
            rows.append([name, accuracy_score(y_true, pred), p, r, f1])
        return (pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'])
                .sort_values('Macro F1', ascending=False).reset_index(drop=True))

    def report_model(name, y_true, pred, classes):
        report = pd.DataFrame(classification_report(
            y_true, pred, labels=np.arange(len(classes)), target_names=classes,
            zero_division=0, output_dict=True,
        )).T.loc[classes]
        display(report.round(3))
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_true, pred, labels=np.arange(len(classes)), display_labels=classes,
            cmap='Blues', xticks_rotation=35, colorbar=False, ax=ax,
        )
        ax.set_title(name + ' — held-out predictions')
        fig.tight_layout()
        plt.show()
        weakest = report['recall'].idxmin()
        print(f"Lowest recall: {weakest} ({report.loc[weakest, 'recall']:.3f}).")

    def predict_net(model, features, rows, batch_size=128):
        model.eval()
        with torch.inference_mode():
            return np.concatenate([
                model(features[chunk].to(device)).argmax(dim=1).cpu().numpy()
                for chunk in np.array_split(rows, max(1, int(np.ceil(len(rows) / batch_size))))
            ])

    def train_net(model, features, labels, train_rows, val_rows, *, epochs, learning_rate, flip=False):
        model = model.to(device)
        label_tensor = torch.as_tensor(labels, dtype=torch.long)
        train_set = TensorDataset(features[train_rows], label_tensor[train_rows])
        loader = DataLoader(train_set, batch_size=64, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        counts = np.bincount(labels[train_rows], minlength=len(classes))
        weights = torch.as_tensor((counts.mean() / counts) ** 0.5, dtype=torch.float32, device=device)
        loss_function = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
        best_f1, history, best_state = -1.0, [], None
        for epoch in range(epochs):
            model.train()
            for x, y in loader:
                if flip:
                    # Horizontal flips preserve facial expression.
                    x = torch.where((torch.rand(len(x), 1, 1, 1) < 0.5), x.flip(-1), x)
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = loss_function(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()
            val_pred = predict_net(model, features, val_rows)
            score = f1_score(labels[val_rows], val_pred, labels=np.arange(len(classes)),
                             average='macro', zero_division=0)
            history.append(score)
            if score > best_f1:
                best_f1 = score
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(best_state)
        return history

    cnn = nn.Sequential(
        nn.Conv2d(1, 16, 5, padding=2), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Dropout(0.30), nn.Linear(48 * 4 * 5, len(classes)),
    )

    class SpeechGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(N_MELS, 64, num_layers=2, dropout=0.2, bidirectional=True, batch_first=True)
            self.output = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, len(classes)))

        def forward(self, x):
            frames = x.squeeze(1).transpose(1, 2)
            mask = frames.abs().sum(dim=2).gt(0)
            seq = self.rnn(frames)[0]
            pooled = (seq * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
            return self.output(pooled)

    svm = make_pipeline(StandardScaler(), SVC(C=5.0, kernel='rbf', class_weight='balanced'))
    svm.fit(mfcc_stats[train], labels[train])
    predictions = {'MFCC + RBF SVM': svm.predict(mfcc_stats[test])}
    validation = {'MFCC + RBF SVM': f1_score(labels[val], svm.predict(mfcc_stats[val]), average='macro')}
    histories = {}

    for name, model in [('Log-mel CNN', cnn), ('Log-mel bidirectional GRU', SpeechGRU())]:
        histories[name] = train_net(model, mel_tensor, labels, train, val, epochs=24, learning_rate=0.0016)
        validation[name] = max(histories[name])
        predictions[name] = predict_net(model, mel_tensor, test)
        print(f'{name} training complete.')

    # Compare results on new speakers
    scores = compare_predictions(labels[test], predictions, classes)
    scores['Validation macro F1'] = scores['Model'].map(validation)
    display(scores.round(3))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name, history in histories.items():
        ax.plot(np.arange(1, len(history) + 1), history, label=name)
    ax.axhline(validation['MFCC + RBF SVM'], color='gray', linestyle='--', label='MFCC + RBF SVM')
    ax.set(xlabel='Epoch', ylabel='Macro F1', title='Validation on unseen actors')
    ax.legend()
    fig.tight_layout()
    plt.show()

    best_val = max(validation, key=validation.get)
    best_test = scores.iloc[0]
    print(f"Validation selected {best_val}. The highest test macro F1 was {best_test['Macro F1']:.3f} "
          f"from {best_test['Model']}.")
    report_model(best_val, labels[test], predictions[best_val], classes)


if __name__ == "__main__":
    main()
