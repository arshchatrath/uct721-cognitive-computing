"""Evaluate chest CT classifiers at the patient level."""


def main():
    # Set up the CT experiment
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from pathlib import Path
    from struct import unpack
    from threading import local
    from time import sleep
    from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
    import os
    import zlib
    import warnings

    from IPython.display import display
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image
    import pydicom
    import requests
    from scipy.stats import fisher_exact
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.models import (
        EfficientNet_B0_Weights, MobileNet_V3_Small_Weights, efficientnet_b0, mobilenet_v3_small,
    )

    warnings.filterwarnings('ignore', message='Invalid value for VR UI:.*', module=r'pydicom\.valuerep')

    SEED = 42
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CACHE = Path(os.environ.get('UCT721_DATA', Path.cwd()))
    CACHE.mkdir(parents=True, exist_ok=True)
    FILE_IDS = {1: '30803809', 2: '30803821', 3: '30803824', 4: '30803827'}
    N_SLICES = 12
    SIZE = 72
    CLASSES = ['CAP', 'COVID-19', 'Normal']
    classes = CLASSES  # Shared reporting functions use this sequence.

    # Turn each CT scan into one stack
    class ZipTail:
        """Expose the downloaded ZIP directory at its original file offset."""
        def __init__(self, content, size):
            self.content = content
            self.size = size
            self.start = size - len(content)
            self.pos = 0

        def seekable(self):
            return True

        def tell(self):
            return self.pos

        def seek(self, offset, whence=0):
            self.pos = (0, self.pos, self.size)[whence] + offset
            return self.pos

        def read(self, size=-1):
            if self.pos < self.start:
                raise ValueError('ZIP directory lies outside the downloaded tail.')
            begin = self.pos - self.start
            end = len(self.content) if size < 0 else begin + size
            data = self.content[begin:end]
            self.pos += len(data)
            return data

    class RemoteStudies:
        def __init__(self, file_id, prefix=None):
            url = 'https://ndownloader.figshare.com/files/' + file_id
            self.url = url
            self.alternate = 'https://api.figshare.com/v2/file/download/' + file_id
            self.prefix = prefix if prefix is not None and prefix.is_file() else None
            self.prefix_size = self.prefix.stat().st_size if self.prefix else 0
            self.sessions = local()
            result = requests.get(url, headers={'Range': 'bytes=-650000'}, timeout=(15, 45))
            result.raise_for_status()
            if result.status_code != 206:
                raise RuntimeError('The server did not supply a ZIP range. Use the full Figshare archive locally.')
            self.size = int(result.headers['Content-Range'].split('/')[-1])
            self.signed = result.url
            with ZipFile(ZipTail(result.content, self.size)) as bundle:
                self.entries = {item.filename: item for item in bundle.infolist()}

        def namelist(self):
            return list(self.entries)

        def fetch(self, start, length):
            end = min(start + length, self.size) - 1
            if self.prefix is not None and end < self.prefix_size:
                with self.prefix.open('rb') as stream:
                    stream.seek(start)
                    return stream.read(end - start + 1)
            if not hasattr(self.sessions, 'http'):
                self.sessions.http = requests.Session()
            for attempt in range(6):
                try:
                    url = (self.signed, self.url, self.alternate)[attempt % 3]
                    with self.sessions.http.get(url, headers={'Range': f'bytes={start}-{end}'},
                                                timeout=(15, 55)) as response:
                        if (response.status_code != 206
                                or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/')):
                            raise OSError('Unexpected ZIP range response.')
                        content = response.content
                        if len(content) != end - start + 1:
                            raise OSError('ZIP range was truncated.')
                    return content
                except (OSError, requests.RequestException):
                    if attempt == 5:
                        raise
                    sleep(attempt + 1)

        def read(self, name):
            entry = self.entries[name]
            start = entry.header_offset
            initial = self.fetch(start, entry.compress_size + 768)
            signature, _, _, _, _, _, _, _, _, name_len, extra_len = unpack('<4s5H3I2H', initial[:30])
            if signature != b'PK\x03\x04':
                raise ValueError(f'Invalid ZIP member header for {name}.')
            payload_start = 30 + name_len + extra_len
            payload = initial[payload_start:payload_start + entry.compress_size]
            if len(payload) != entry.compress_size:
                payload = self.fetch(start + payload_start, entry.compress_size)
            if entry.compress_type == ZIP_DEFLATED:
                payload = zlib.decompress(payload, -15)
            elif entry.compress_type != ZIP_STORED:
                raise ValueError(f'Unsupported ZIP compression method {entry.compress_type}.')
            if zlib.crc32(payload) != entry.CRC:
                raise ValueError(f'ZIP checksum failed for {name}.')
            return payload

    def numerical_tag(ds, name):
        value = ds.get(name)
        try:
            return float(value) if value is not None else np.nan
        except (TypeError, ValueError):
            return np.nan

    def axial_position(ds):
        if 'ImagePositionPatient' in ds and 'ImageOrientationPatient' in ds:
            direction = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
            return float(np.dot(np.cross(direction[0], direction[1]), ds.ImagePositionPatient))
        return float(ds.InstanceNumber)

    def noise_proxy(hu):
        """Robust high-frequency variation in selected homogeneous soft-tissue tiles."""
        h, w = hu.shape
        tile_noise = []
        for i in range(h // 4, 3 * h // 4 - 31, 32):
            for j in range(w // 4, 3 * w // 4 - 31, 32):
                tile = hu[i:i + 32, j:j + 32]
                if np.mean((tile >= -45) & (tile <= 140)) < 0.95 or not -10 < np.median(tile) < 100:
                    continue
                delta = np.concatenate([np.diff(tile, axis=0).ravel(), np.diff(tile, axis=1).ravel()])
                sigma = np.median(np.abs(delta - np.median(delta))) / (0.67449 * np.sqrt(2))
                if sigma > 0:
                    tile_noise.append(float(sigma))
        return float(np.median(tile_noise)) if tile_noise else np.nan

    def median_available(values):
        values = np.asarray(values, dtype=float)
        return float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else np.nan

    def slice_view(blob):
        ds = pydicom.dcmread(BytesIO(blob))
        hu = ds.pixel_array.astype(np.float32) * float(ds.get('RescaleSlope', 1)) + float(ds.get('RescaleIntercept', 0))
        resized = Image.fromarray(hu).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        scaled = np.clip((np.asarray(resized) + 1000.0) / 1350.0, 0, 1)
        return {
            'z': axial_position(ds), 'image': np.rint(255 * scaled).astype(np.uint8),
            'thickness': numerical_tag(ds, 'SliceThickness'), 'ctdi': numerical_tag(ds, 'CTDIvol'),
            'mas': numerical_tag(ds, 'Exposure'), 'noise': noise_proxy(hu),
            'scanner': str(ds.get('ManufacturerModelName', 'Unknown')).strip(),
            'kernel': str(ds.get('ConvolutionKernel', 'Unknown')).strip(),
            'series': str(ds.get('SeriesInstanceUID', '')),
        }

    def build_subset(cohort):
        target = CACHE / f'spgc-stack-v3-{cohort}.npz'
        if target.is_file():
            with np.load(target) as saved:
                return saved['volume'], pd.read_json(BytesIO(saved['meta'].item().encode()), orient='table')
        candidates = [Path(f'SPGC-Test-{cohort}.zip'), CACHE / f'SPGC-Test-{cohort}.zip', CACHE / f'ct{cohort}.zip']
        archive_path = next((path for path in candidates if path.is_file()), None)
        archive = (ZipFile(archive_path) if archive_path is not None else
                   RemoteStudies(FILE_IDS[cohort], prefix=CACHE / f'ct{cohort}.part'))
        try:
            names = archive.namelist()
            label_file = next(name for name in names if Path(name).name == f'test-{cohort}-labels.csv')
            labels = pd.read_csv(BytesIO(archive.read(label_file)))
            dcm = defaultdict(list)
            for name in names:
                if name.lower().endswith('.dcm') and not name.startswith('__MACOSX/'):
                    dcm[Path(name).parent.name].append(name)
            selected, slices_per_study = [], []
            for study in labels['Study']:
                slices = sorted(dcm[study], key=lambda name: int(Path(name).stem[2:]))
                if len(slices) < N_SLICES:
                    raise ValueError(f'{study} contains too few CT slices.')
                sample = np.rint(np.linspace(0.08, 0.92, N_SLICES) * (len(slices) - 1)).astype(int)
                selected.extend(slices[i] for i in sample)
                slices_per_study.append(len(slices))

            def process(name):
                return slice_view(archive.read(name))

            workers = 5 if archive_path is not None else 12
            with ThreadPoolExecutor(max_workers=workers) as pool:
                all_slices = list(pool.map(process, selected))
            stacks, records = [], []
            names_to_labels = {'cap': 'CAP', 'covid-19': 'COVID-19', 'normal': 'Normal'}
            for i, row in labels.iterrows():
                stack = sorted(all_slices[i * N_SLICES:(i + 1) * N_SLICES], key=lambda s: s['z'])
                if len({slice_['series'] for slice_ in stack}) != 1:
                    raise ValueError(f'{row.Study} samples multiple CT series.')
                stacks.append(np.stack([slice_['image'] for slice_ in stack]))
                meta = {key: median_available([slice_[key] for slice_ in stack])
                        for key in ('thickness', 'ctdi', 'mas', 'noise')}
                records.append(dict(meta, study=row.Study, label=names_to_labels[row.Label.strip().lower()],
                                    cohort=cohort, total_slices=slices_per_study[i],
                                    scanner=stack[0]['scanner'], kernel=stack[0]['kernel']))
        finally:
            if archive_path is not None:
                archive.close()
        volume, metadata = np.stack(stacks), pd.DataFrame(records)
        partial = target.with_suffix('.tmp.npz')
        np.savez_compressed(partial, volume=volume, meta=metadata.to_json(orient='table'))
        partial.replace(target)
        print(f'Cohort {cohort}: sampled {len(metadata)} studies.', flush=True)
        return volume, metadata

    subsets = [build_subset(i) for i in FILE_IDS]
    volumes = np.concatenate([volume for volume, _ in subsets])
    metadata = pd.concat([frame for _, frame in subsets], ignore_index=True)
    assert len(metadata) == 130 and metadata['study'].is_unique
    display(pd.crosstab(metadata['cohort'], metadata['label']).reindex(columns=CLASSES, fill_value=0))
    display(metadata[['thickness', 'ctdi', 'mas', 'noise']].describe().round(2))

    # Train and test the scan classifiers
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

    labels = pd.Categorical(metadata['label'], categories=CLASSES).codes.astype(np.int64)
    strata = metadata['cohort'].astype(str) + ':' + metadata['label']
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = list(cv.split(volumes, strata))
    volume_tensor = torch.from_numpy(volumes).float().unsqueeze(1) / 255

    def block3d(in_channels, out_channels, depth_stride):
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=(depth_stride, 2, 2), padding=1),
            nn.BatchNorm3d(out_channels), nn.ReLU(),
        )

    def fit_3d(train, test, seed):
        torch.manual_seed(seed)
        model = nn.Sequential(
            block3d(1, 12, 1), block3d(12, 24, 2), block3d(24, 40, 2),
            nn.AdaptiveAvgPool3d((2, 2, 2)), nn.Flatten(), nn.Dropout(0.25), nn.Linear(320, len(CLASSES)),
        ).to(device)
        loader = DataLoader(
            TensorDataset(volume_tensor[train], torch.from_numpy(labels[train])),
            batch_size=12, shuffle=True, generator=torch.Generator().manual_seed(seed),
        )
        proportions = np.bincount(labels[train], minlength=len(CLASSES))
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(
            np.sqrt(proportions.mean() / proportions), dtype=torch.float32, device=device
        ))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
        for _ in range(18):
            model.train()
            for x, y in loader:
                flips = torch.rand(len(x), 1, 1, 1, 1) < 0.5
                x = torch.where(flips, x.flip(-1), x).to(device)
                y = y.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            return model(volume_tensor[test].to(device)).argmax(dim=1).cpu().numpy()

    def volume_embeddings(encoder):
        encoder = encoder.eval().to(device)
        slices = volume_tensor[:, 0].reshape(-1, 1, SIZE, SIZE)
        batches = []
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
        with torch.inference_mode():
            for chunk in slices.split(48):
                inputs = F.interpolate(chunk.to(device), (96, 96), mode='bilinear', align_corners=False)
                batches.append(encoder((inputs.repeat(1, 3, 1, 1) - mean) / std).flatten(1).cpu().numpy())
        sequence = np.concatenate(batches).reshape(len(volumes), N_SLICES, -1)
        regional = [part.mean(axis=1) for part in np.array_split(sequence, 3, axis=1)]
        return np.concatenate([*regional, sequence.std(axis=1)], axis=1)

    mobile = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    mobile.classifier = nn.Identity()
    efficient = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    efficient.classifier = nn.Identity()
    embeddings = {
        'MobileNetV3 Small transfer': volume_embeddings(mobile),
        'EfficientNet-B0 transfer': volume_embeddings(efficient),
    }
    predictions = {name: np.full(len(labels), -1) for name in ['3D CNN', *embeddings, 'Majority baseline']}
    for fold, (train, test) in enumerate(folds, start=1):
        predictions['3D CNN'][test] = fit_3d(train, test, SEED + fold)
        predictions['Majority baseline'][test] = np.bincount(labels[train]).argmax()
        with threadpool_limits(limits=3):
            for name, X in embeddings.items():
                head = make_pipeline(StandardScaler(), LogisticRegression(
                    C=0.025, class_weight='balanced', max_iter=1000, random_state=SEED
                ))
                head.fit(X[train], labels[train])
                predictions[name][test] = head.predict(X[test])
        print(f'Fold {fold} completed.')
    assert all(np.all(pred >= 0) for pred in predictions.values())
    results = compare_predictions(labels, predictions, CLASSES)
    display(results.round(3))
    imaging = results.loc[results['Model'].ne('Majority baseline')].iloc[0]
    model_name = imaging['Model']
    pred = predictions[model_name]
    print(f"{model_name} had the highest imaging-model macro F1 ({imaging['Macro F1']:.3f}).")
    report_model(model_name, labels, pred, CLASSES)

    # Check which scan settings scored highest
    metadata['Dose band'] = pd.cut(
        metadata['ctdi'].where(metadata['ctdi'] > 0), bins=[0, 1, 3, np.inf],
        labels=['≤1 mGy', '>1–3 mGy', '>3 mGy'], include_lowest=False,
    ).astype('string')
    noise_edges = metadata['noise'].quantile([1/3, 2/3]).to_numpy()
    metadata['Noise band'] = pd.cut(
        metadata['noise'], bins=[-np.inf, *noise_edges, np.inf], labels=['Lower', 'Middle', 'Higher']
    ).astype('string')
    metadata['Thickness (mm)'] = metadata['thickness'].round(2)

    def subgroup_metrics(frame):
        idx = frame.index.to_numpy()
        y_true, y_pred = labels[idx], pred[idx]
        available = np.unique(y_true)
        supported_predictions = np.isin(y_pred, available)
        return {
            'Studies': len(idx),
            'Diagnoses': len(available),
            'Accuracy': accuracy_score(y_true, y_pred),
            'Macro F1': f1_score(y_true, y_pred, labels=available, average='macro', zero_division=0),
            'Predictions outside subgroup labels': int((~supported_predictions).sum()),
        }

    cohort_table = pd.DataFrame([
        dict(Cohort=cohort, **subgroup_metrics(frame), **{
            'Median thickness (mm)': frame['thickness'].median(),
            'Median CTDIvol (mGy)': frame['ctdi'].median(),
            'Median noise proxy (HU)': frame['noise'].median(),
        })
        for cohort, frame in metadata.groupby('cohort')
    ])
    display(cohort_table.round(3))
    print(f'Noise tertile cutoffs: {noise_edges[0]:.2f} and {noise_edges[1]:.2f} HU.')
    print('Studies with dose index:', metadata['Dose band'].notna().sum(), 'of', len(metadata))
    group_columns = ['Thickness (mm)', 'Dose band', 'Noise band']
    complete = metadata.dropna(subset=group_columns)
    protocol_table = pd.DataFrame([
        dict(zip(group_columns, protocol), **subgroup_metrics(frame))
        for protocol, frame in complete.groupby(group_columns, observed=True)
    ]).sort_values(['Studies', 'Macro F1'], ascending=False)
    display(protocol_table.round(3).reset_index(drop=True))
    eligible = protocol_table.loc[protocol_table['Studies'].ge(8) & protocol_table['Diagnoses'].eq(3)]
    if len(eligible):
        leader = eligible.sort_values('Macro F1', ascending=False).iloc[0]
        print(f"Best supported observed combination: {leader['Thickness (mm)']:g} mm, "
              f"{leader['Dose band']}, {leader['Noise band'].lower()} noise. "
              f"Macro F1 {leader['Macro F1']:.3f} across {leader['Studies']} studies.")
        if len(eligible) == 1:
            print('Only one combination met the three-diagnosis and sample-size criteria.')
    else:
        print('No complete setting combination has at least eight studies and all three diagnoses.')
        print('The four cohort summaries provide the supported acquisition-level comparison.')

    # Compare the cardiac-related cohort
    comparison_rows = []
    for cohort, frame in metadata.loc[metadata['cohort'].isin([2, 3])].groupby('cohort'):
        for label_id, label_name in enumerate(CLASSES):
            idx = frame.index[frame['label'].eq(label_name)].to_numpy()
            comparison_rows.append({
                'Cohort': cohort, 'Diagnosis': label_name, 'Studies': len(idx),
                'Correct': int(np.sum(pred[idx] == label_id)), 'Recall': float(np.mean(pred[idx] == label_id)),
            })
    cardiac_context = pd.DataFrame(comparison_rows)
    display(cardiac_context.round(3))
    recall_delta = cardiac_context.pivot(index='Diagnosis', columns='Cohort', values='Recall')
    recall_delta['Test 2 minus Test 3'] = recall_delta[2] - recall_delta[3]
    display(recall_delta.round(3))

    clinical_file = Path('cardiac_status.csv')
    if clinical_file.is_file():
        from scipy.stats.contingency import odds_ratio

        clinical = pd.read_csv(clinical_file, usecols=['Study', 'Cardiac_history'])
        joined = metadata.merge(clinical, left_on='study', right_on='Study', validate='one_to_one')
        joined = joined.dropna(subset='Cardiac_history')
        if not joined['Cardiac_history'].isin([0, 1]).all():
            raise ValueError('Cardiac_history must contain 0, 1 or missing values.')
        clinical_rows = []
        for diagnosis in CLASSES:
            cross = pd.crosstab(joined['Cardiac_history'], joined['label'].eq(diagnosis)).reindex(
                index=[1, 0], columns=[True, False], fill_value=0,
            )
            counts = cross.to_numpy()
            if not counts.sum(axis=0).all() or not counts.sum(axis=1).all():
                continue
            estimate = odds_ratio(counts)
            interval = estimate.confidence_interval()
            clinical_rows.append([diagnosis, len(joined), estimate.statistic, interval.low, interval.high,
                                  fisher_exact(counts).pvalue])
        if clinical_rows:
            tests = pd.DataFrame(clinical_rows, columns=['Diagnosis vs. others', 'Studies', 'Odds ratio',
                                                        '95% CI low', '95% CI high', 'Fisher p'])
            tests = tests.sort_values('Fisher p')
            tests['Holm-adjusted p'] = np.minimum(1, np.maximum.accumulate(
                tests['Fisher p'].to_numpy() * np.arange(len(tests), 0, -1)
            ))
            display(tests.round(3))
        else:
            print('The provided cardiac-status records lack both groups for an association estimate.')
    else:
        print('Individual cardiac status is unavailable in the public data, so no patient-level association can be estimated.')


if __name__ == "__main__":
    main()
