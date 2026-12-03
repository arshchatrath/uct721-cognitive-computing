"""Compare four methods for classifying OAHEGA facial expressions."""


def main():
    # Prepare the face images
    from collections import defaultdict
    from hashlib import sha256
    from random import Random
    from io import BytesIO
    from pathlib import PurePosixPath

    from IPython.display import display
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageOps
    from skimage.feature import hog
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    import torch
    from threadpoolctl import threadpool_limits
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.models import (
        MobileNet_V3_Small_Weights, ShuffleNet_V2_X1_0_Weights, mobilenet_v3_small, shufflenet_v2_x1_0,
    )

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
    ASSIGNED_ARCHIVE = Path('emotion-recognition-dataset.zip')
    OAHEGA_URL = (
        'https://data.mendeley.com/public-files/datasets/5ck5zz6f2c/files/'
        '41052845-a3fc-4a8c-b47c-ce5ff020ad64/file_downloaded'
    )
    benchmark = CACHE / 'oahega-v2-benchmark.zip'
    if benchmark.is_file():
        archive = benchmark
    elif ASSIGNED_ARCHIVE.is_file():
        archive = ASSIGNED_ARCHIVE
    else:
        archive = download(OAHEGA_URL, 'oahega-v2.zip')

    # Selected 2 MiB regions in the authors' archive, in sampling order for each class.
    BLOCK_SIZE = 2 * 1024**2
    BLOCKS = {'ahegao': [92, 65, 93, 34, 16, 32, 78, 59, 119, 97, 30, 47, 74, 9, 96, 52, 87, 51, 26, 38, 70, 1, 114,
                21, 7, 79, 63, 82, 8, 67, 46, 90, 66, 60, 62, 76, 85, 22, 41, 98, 109, 61, 99, 112, 24, 6,
                50, 68, 18, 49, 118, 42, 2],
     'angry': [169, 199, 124, 132, 156, 143, 141, 161, 171, 178, 196, 189, 175, 180, 166, 123, 150, 149, 181,
               121, 172, 154, 184, 190, 155, 144, 145, 163, 122, 158, 134, 191, 177, 152],
     'happy': [296, 317, 207, 285, 226, 232, 245, 299, 270, 310, 383, 257, 301, 248, 291, 251, 324, 236, 345,
               347, 348, 339, 350, 343, 354],
     'neutral': [475, 479, 406, 470, 472, 467, 473, 471, 466, 476, 474, 469, 465, 478, 468, 464, 407, 463,
                 405, 477, 528, 431, 413, 507, 559, 428, 627, 547],
     'sad': [707, 902, 820, 817, 865, 896, 693, 765, 811, 834, 690, 892, 809, 891, 867, 685, 768, 798, 814,
             864, 870, 821, 667, 712, 886],
     'surprise': [1009, 952, 929, 975, 938, 923, 967, 966, 968, 926, 932, 980, 1001, 965, 941, 1004, 925,
                  936, 920, 1000, 957, 984, 942, 1008, 959, 1006, 996, 981, 1002, 917, 921, 937, 944, 978,
                  946, 1007]}
    ORIGINAL_COUNTS = {'ahegao': 1205, 'angry': 1313, 'happy': 3740, 'neutral': 4027, 'sad': 3934, 'surprise': 1234}

    def benchmark_members(bundle):
        names = bundle.namelist()
        if 'oahega-benchmark-manifest.json' in names:
            return [name for name in names if not name.endswith('oahega-benchmark-manifest.json')]
        pools = defaultdict(lambda: defaultdict(list))
        for entry in bundle.infolist():
            path = PurePosixPath(entry.filename)
            if len(path.parts) < 2 or path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                continue
            label = path.parent.name.lower()
            block = entry.header_offset // BLOCK_SIZE
            fits_in_block = (entry.header_offset + entry.compress_size + 512) // BLOCK_SIZE == block
            if label in BLOCKS and block in BLOCKS[label] and fits_in_block:
                pools[label][block].append(entry.filename)
        selected = []
        for label, blocks in BLOCKS.items():
            files = [name for block in blocks for name in pools[label][block]]
            if len(files) < 480:
                raise ValueError('Use the original OAHEGA v2 ZIP from Mendeley Data.')
            Random(f'42-{label}').shuffle(files)
            selected.extend(files[:480])
        return selected
    print(f'Archive: {archive.name}. Device: {device}.')

    samples, pixels, unreadable = [], [], 0
    with ZipFile(archive) as bundle:
        for member in sorted(benchmark_members(bundle)):
            path = PurePosixPath(member)
            if (len(path.parts) < 2 or path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
                    or '__MACOSX' in path.parts or path.name.startswith('.')):
                continue
            try:
                with Image.open(BytesIO(bundle.read(member))) as image:
                    arr = np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize(
                        (48, 48), Image.Resampling.BILINEAR,
                    ))
            except OSError:
                unreadable += 1
                continue
            split = next((part.lower() for part in path.parts[:-2] if part.lower() in {'train', 'test'}), 'all')
            samples.append((path.parent.name.lower(), split, sha256(arr.tobytes()).hexdigest()))
            pixels.append(arr)
    if not pixels:
        raise ValueError('The archive must contain images in class-named folders.')
    rgb_images = np.stack(pixels)
    images = np.rint(rgb_images @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
    del pixels
    records = pd.DataFrame(samples, columns=['label', 'split', 'hash'])
    conflicting = records.groupby('hash')['label'].transform('nunique').gt(1)
    usable = records.loc[~conflicting].sort_values('split', kind='stable').drop_duplicates('hash')
    if {'train', 'test'} <= set(usable['split']):
        # Prefer the provided test copy when an identical image is also in training.
        train_pool = usable.index[usable['split'].eq('train')].to_numpy()
        test_pool = usable.index[usable['split'].eq('test')].to_numpy()
    else:
        train_pool, test_pool = train_test_split(
            usable.index.to_numpy(), test_size=0.2, stratify=usable['label'], random_state=SEED
        )
    classes = sorted(usable['label'].unique())
    if classes != ['ahegao', 'angry', 'happy', 'neutral', 'sad', 'surprise']:
        raise ValueError(f'Unexpected OAHEGA classes: {classes}')
    labels = pd.Categorical(records['label'], categories=classes).codes.astype(np.int64)

    development = train_pool
    test = test_pool
    train, val = train_test_split(development, test_size=0.17, stratify=labels[development], random_state=SEED)
    assert not set(records.loc[development, 'hash']) & set(records.loc[test, 'hash'])
    print(f'{len(records):,} decoded images, {unreadable} unreadable images, {len(usable):,} distinct usable images.')
    display(pd.DataFrame({
        'Images in OAHEGA release': pd.Series(ORIGINAL_COUNTS),
        'Decoded benchmark images': records['label'].value_counts(),
    }).reindex(classes))
    display(pd.DataFrame({
        name: pd.Series(records.loc[partition, 'label']).value_counts().reindex(classes, fill_value=0)
        for name, partition in [('Train', train), ('Validation', val), ('Test', test)]
    }))

    # Train two models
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

    used = np.concatenate([train, val, test])
    image_tensor = torch.from_numpy(images.copy()).unsqueeze(1).float() / 255.0
    predictions, validation = {}, {}

    hog_matrix = np.stack([hog(images[i], orientations=9, pixels_per_cell=(8, 8),
                               cells_per_block=(2, 2), block_norm='L2-Hys') for i in used])
    cut, holdout_start = len(train), len(train) + len(val)
    svm = make_pipeline(StandardScaler(), LinearSVC(class_weight='balanced', C=0.02, random_state=SEED))
    svm.fit(hog_matrix[:cut], labels[train])
    predictions['HOG + linear SVM'] = svm.predict(hog_matrix[holdout_start:])
    validation['HOG + linear SVM'] = f1_score(labels[val], svm.predict(hog_matrix[cut:holdout_start]), average='macro')

    def conv_block(in_channels, out_channels, stride=1):
        pool = nn.MaxPool2d(2) if stride == 1 else nn.Identity()
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                             nn.BatchNorm2d(out_channels), nn.ReLU(), pool)

    cnn = nn.Sequential(
        conv_block(1, 24, stride=2), conv_block(24, 48), conv_block(48, 80),
        nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(0.25),
        nn.Linear(80 * 9, 96), nn.ReLU(), nn.Dropout(0.30), nn.Linear(96, len(classes)),
    )
    history = train_net(cnn, image_tensor, labels, train, val, epochs=18, learning_rate=0.0015, flip=True)
    validation['CNN from scratch'] = max(history)
    predictions['CNN from scratch'] = predict_net(cnn, image_tensor, test)
    print('CNN training complete.')

    # Try two pretrained models and compare all four
    def imagenet_features(encoder):
        encoder = encoder.to(device).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
        batches = []
        with torch.inference_mode():
            for rows in np.array_split(used, int(np.ceil(len(used) / 96))):
                pixels = torch.from_numpy(rgb_images[rows]).permute(0, 3, 1, 2).to(device).float() / 255
                inputs = F.interpolate(pixels, (80, 80), mode='bilinear', align_corners=False)
                inputs = (inputs - mean) / std
                batches.append(encoder(inputs).flatten(1).cpu().numpy())
        return np.concatenate(batches)

    mobile = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT, progress=False)
    mobile.classifier = nn.Identity()
    shuffle = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT, progress=False)
    shuffle.fc = nn.Identity()
    for name, model in [('MobileNetV3 Small transfer', mobile), ('ShuffleNetV2 transfer', shuffle)]:
        embedding = imagenet_features(model)
        head = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.03, class_weight='balanced', max_iter=800, random_state=SEED
        ))
        with threadpool_limits(limits=3):
            head.fit(embedding[:cut], labels[train])
        validation[name] = f1_score(labels[val], head.predict(embedding[cut:holdout_start]), average='macro')
        predictions[name] = head.predict(embedding[holdout_start:])
        print(f'{name} complete.')

    results = compare_predictions(labels[test], predictions, classes)
    results['Validation macro F1'] = results['Model'].map(validation)
    display(results.round(3))
    best_val = max(validation, key=validation.get)
    best_test = results.iloc[0]
    print(f"Validation selected {best_val}. On the test set, {best_test['Model']} had the highest macro F1 "
          f"({best_test['Macro F1']:.3f}).")
    report_model(best_val, labels[test], predictions[best_val], classes)


if __name__ == "__main__":
    main()
