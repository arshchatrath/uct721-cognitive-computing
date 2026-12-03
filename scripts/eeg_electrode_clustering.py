"""Group EEG electrodes and compare DEAP video trials."""


def main():
    # Read the electrode signals
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from scipy.spatial.distance import cdist
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import (
        adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score,
    )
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
    data = load_csv('features_raw.csv', 'eeg2.zip', 'samnikolas/eeg-dataset')
    signals = data.loc[:, ~data.columns.str.startswith('Unnamed:')].apply(pd.to_numeric)
    print(f'{signals.shape[0]:,} samples from {signals.shape[1]} scalp electrodes')
    display(signals.describe().T[['mean', 'std', 'min', 'max']].round(2).head(8))

    # Try different ways to group electrodes
    signals = signals.interpolate(limit_direction='both').dropna(axis=1)
    signals = signals.loc[:, signals.std(ddof=0).gt(0)]

    def traces(samples):
        centered = samples - samples.mean(axis=0)
        scale = samples.std(axis=0)
        standardized = centered / np.where(scale > 0, scale, 1)
        return (standardized / np.sqrt(len(samples))).T

    def medoid_labels(X, k):
        """Minimize the sum of distances to the nearest medoid by exhaustive single swaps."""
        distances = cdist(X, X)
        rng = np.random.default_rng(SEED)
        best_cost = np.inf
        for _ in range(8):
            medoids = rng.choice(len(X), size=k, replace=False)
            cost = distances[:, medoids].min(axis=1).sum()
            while True:
                next_cost, next_medoids = cost, medoids
                remaining = np.setdiff1d(np.arange(len(X)), medoids)
                for slot in range(k):
                    for candidate in remaining:
                        trial = medoids.copy()
                        trial[slot] = candidate
                        score = distances[:, trial].min(axis=1).sum()
                        if score < next_cost - 1e-10:
                            next_cost, next_medoids = score, trial
                if next_cost >= cost - 1e-10:
                    break
                medoids, cost = next_medoids, next_cost
            if cost < best_cost:
                best_cost, best_medoids = cost, medoids.copy()
        return distances[:, best_medoids].argmin(axis=1)

    methods = {
        'K-means': lambda x, k: KMeans(n_clusters=k, n_init=25, random_state=SEED).fit_predict(x),
        'K-medoids': medoid_labels,
        'Agglomerative (Ward)': lambda x, k: AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(x),
    }

    X = traces(signals.to_numpy())
    assignments, scores = {}, []
    with threadpool_limits(limits=3):
        for name, method in methods.items():
            for k in range(2, 9):
                labels = method(X, k)
                assignments[name, k] = labels
                scores.append([name, k, silhouette_score(X, labels),
                               davies_bouldin_score(X, labels), calinski_harabasz_score(X, labels)])
    table = pd.DataFrame(scores, columns=['Method', 'k', 'Silhouette ↑', 'Davies–Bouldin ↓', 'Calinski–Harabasz ↑'])
    table = table.sort_values('Silhouette ↑', ascending=False).reset_index(drop=True)
    display(table.groupby('Method', sort=False).head(1).round(3))
    display(table.round(3))

    # Show the groups and check if they hold up
    best = table.iloc[0]
    method, k = best['Method'], int(best['k'])
    labels = assignments[method, k]
    groups = pd.DataFrame({'electrode': signals.columns, 'cluster': labels + 1})
    summary = groups.groupby('cluster')['electrode'].agg(size='size', electrodes=', '.join)
    summary['Mean within-cluster correlation'] = [
        signals[groups.loc[groups['cluster'].eq(cluster), 'electrode']].corr().to_numpy()[
            np.triu_indices(size, k=1)
        ].mean() if size > 1 else np.nan
        for cluster, size in summary['size'].items()
    ]
    with pd.option_context('display.max_colwidth', None):
        display(summary.round(3))

    rng = np.random.default_rng(SEED)
    blocks = np.array_split(signals.to_numpy(), 16)
    stability = []
    with threadpool_limits(limits=3):
        for _ in range(20):
            sampled = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
            stability.append(adjusted_rand_score(labels, methods[method](traces(sampled), k)))

    order = np.argsort(labels, kind='stable')
    correlations = signals.corr().iloc[order, order]
    fig, ax = plt.subplots(figsize=(9, 7))
    plot = ax.imshow(correlations, vmin=-1, vmax=1, cmap='coolwarm')
    ticks = np.arange(len(correlations))
    ax.set_xticks(ticks, correlations.columns, rotation=90)
    ax.set_yticks(ticks, correlations.index)
    for boundary in np.flatnonzero(np.diff(labels[order])) + 0.5:
        ax.axhline(boundary, color='black', linewidth=0.7)
        ax.axvline(boundary, color='black', linewidth=0.7)
    fig.colorbar(plot, ax=ax, label='Pearson correlation')
    ax.set_title('Electrode correlations ordered by cluster')
    fig.tight_layout()
    plt.show()

    q = np.quantile(stability, [0.10, 0.50, 0.90])
    print(f"{method} with k={k} had the highest silhouette ({best['Silhouette ↑']:.3f}).")
    print(f'Block-resample adjusted Rand index: median {q[1]:.2f}, 10th–90th percentile {q[0]:.2f}–{q[2]:.2f}.')

    # Repeat the grouping for named videos
    import pickletools

    PARTICIPANT = 1
    RATE = 128
    N_BASELINE = 3 * RATE
    trial_names = (f's{PARTICIPANT:02d}.dat', f'deap-s{PARTICIPANT:02d}.zip')
    video_names = ('video_list.csv', 'video_list.xlsx', 'deap-videos.xlsx')
    trial_path = next((CACHE / name for name in trial_names if (CACHE / name).is_file()), None)
    video_path = next((CACHE / name for name in video_names if (CACHE / name).is_file()), None)

    if trial_path is None or video_path is None:
        print('DEAP comparison skipped. See the README for the optional trial and video files.')
    else:
        if trial_path.suffix == '.zip':
            with ZipFile(trial_path) as archive:
                name = next(name for name in archive.namelist() if Path(name).name == f's{PARTICIPANT:02d}.dat')
                body = archive.read(name)
        else:
            body = trial_path.read_bytes()

        # Parse the numeric payload without loading executable pickle objects.
        n_bytes = 40 * 40 * 8064 * 8
        for opcode, payload, _ in pickletools.genops(body):
            if opcode.name in {'BINUNICODE', 'BINBYTES', 'BINSTRING', 'BINBYTES8', 'BYTEARRAY8'} and len(payload) == n_bytes:
                payload = payload.encode('latin1') if isinstance(payload, str) else payload
                video_data = np.frombuffer(payload, dtype='<f8').reshape(40, 40, 8064)[:, :32, :]
                break
        else:
            raise ValueError('Could not recover the published DEAP numeric array.')

        video_reader = pd.read_csv if video_path.suffix == '.csv' else pd.read_excel
        metadata = video_reader(video_path, usecols=['Experiment_id', 'Artist', 'Title', 'AVG_Arousal'])
        metadata = metadata.dropna(subset='Experiment_id').set_index('Experiment_id').sort_index()
        assert metadata.index.to_list() == list(range(1, 41))
        if len(signals) != video_data.shape[2] or signals.shape[1] != video_data.shape[1]:
            raise ValueError('The video comparison expects the 8,064-sample, 32-channel assigned recording.')

        observed = signals.to_numpy()
        reference_trial = next((
            i + 1 for i, trial in enumerate(video_data)
            if np.allclose(trial.T, observed, rtol=1e-10, atol=1e-10)
        ), None)
        if reference_trial is not None:
            error = np.max(np.abs(video_data[reference_trial - 1].T - observed))
            artist, title = metadata.loc[reference_trial, ['Artist', 'Title']]
            print(f'The assigned CSV matches participant {PARTICIPANT:02d}, video {reference_trial}: {artist} — {title}.')
            print(f'Maximum discrepancy across all 258,048 EEG values: {error:.2g}.')
        else:
            print(f'The 40 named trials form a supplementary analysis for DEAP participant {PARTICIPANT:02d}.')
            print('The assigned CSV has no verified experiment ID for this participant.')

        trial_labels = {}
        stimulus_rows = []
        with threadpool_limits(limits=3):
            for video, trial in enumerate(video_data, start=1):
                trial_X = traces(trial[:, N_BASELINE:].T)
                membership = methods[method](trial_X, k)
                trial_labels[video] = membership
                stimulus_rows.append({
                    'Experiment_id': video, 'Silhouette': silhouette_score(trial_X, membership),
                    'ARI vs. assigned CSV': adjusted_rand_score(labels, membership),
                })
        stimulus_results = metadata.join(pd.DataFrame(stimulus_rows).set_index('Experiment_id'))
        display(stimulus_results.round(3))

        examples = set(stimulus_results['AVG_Arousal'].nsmallest(2).index)
        examples.update(stimulus_results['AVG_Arousal'].nlargest(2).index)
        if reference_trial is not None:
            examples.add(reference_trial)
        locations = []
        for video in sorted(examples):
            for group in range(k):
                channel_names = signals.columns[trial_labels[video] == group]
                locations.append((video, stimulus_results.loc[video, 'Title'], group + 1, ', '.join(channel_names)))
        with pd.option_context('display.max_colwidth', None):
            display(pd.DataFrame(locations, columns=['Experiment_id', 'Video', 'Group', 'Electrodes']))

        range_ari = stimulus_results['ARI vs. assigned CSV'].quantile([0, 0.5, 1])
        print(f'Partition agreement with the supplied recording ranged from {range_ari.iloc[0]:.2f} '
              f'to {range_ari.iloc[-1]:.2f} across videos, with median {range_ari.iloc[1]:.2f}.')


if __name__ == "__main__":
    main()
