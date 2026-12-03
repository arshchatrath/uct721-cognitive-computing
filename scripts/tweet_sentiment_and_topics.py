"""Benchmark sentiment methods and find topics in mental-health tweets."""


def main():
    # Prepare the tweets
    import html
    import re

    from IPython.display import display
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay, accuracy_score, cohen_kappa_score, precision_recall_fscore_support,
    )
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from textblob import TextBlob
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
    CLASSES = ['negative', 'neutral', 'positive']
    data = load_csv('Mental-Health-Twitter.csv', 'nlp.zip', 'infamouscoder/mental-health-social-media')

    def clean_post(text):
        text = html.unescape(text)
        text = re.sub(r'https?://\S+|www\.\S+|(?<!\w)@\w+|(?i:\bHTTPURL\b|\bRT\b)', ' ', text)
        text = re.sub(r'#(?=\w)', '', text)
        return ' '.join(text.split()).casefold()

    posts = data['post_text'].dropna().map(clean_post)
    posts = posts.loc[posts.ne('')].drop_duplicates().reset_index(drop=True)
    print(f'{len(posts):,} distinct, nonempty mental-health posts')

    def tweet_eval(split):
        base = 'https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/'
        x = download(base + f'{split}_text.txt', f'tweeteval-{split}-text.txt').read_text(encoding='utf-8').splitlines()
        raw_y = download(base + f'{split}_labels.txt', f'tweeteval-{split}-labels.txt').read_text(encoding='utf-8').splitlines()
        assert len(x) == len(raw_y)
        dataset = pd.DataFrame({'text': [clean_post(text) for text in x],
                                'sentiment': [CLASSES[int(label)] for label in raw_y]})
        return dataset.loc[dataset['text'].ne('')].drop_duplicates('text')

    train = tweet_eval('train')
    test = tweet_eval('test')
    test = test.loc[~test['text'].isin(train['text'])]
    display(pd.DataFrame({'Train': train['sentiment'].value_counts(), 'Test': test['sentiment'].value_counts()}))

    # Compare ways to predict sentiment
    def textblob_predict(texts):
        polarity = np.asarray([TextBlob(text).sentiment.polarity for text in texts])
        return np.select([polarity < -0.05, polarity > 0.05], ['negative', 'positive'], default='neutral')

    classifiers = {
        'Logistic regression': LogisticRegression(max_iter=1000, C=4, class_weight='balanced', random_state=SEED),
        'Multinomial naive Bayes': MultinomialNB(alpha=0.35),
    }
    benchmark_pred, target_pred = {}, {}
    with threadpool_limits(limits=3):
        for name, classifier in classifiers.items():
            model = make_pipeline(TfidfVectorizer(
                min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=60000
            ), classifier)
            model.fit(train['text'], train['sentiment'])
            benchmark_pred[name] = model.predict(test['text'])
            target_pred[name] = model.predict(posts)

    benchmark_pred['TextBlob'] = textblob_predict(test['text'])
    target_pred['TextBlob'] = textblob_predict(posts)
    rows = []
    for name, pred in benchmark_pred.items():
        precision, recall, f1, _ = precision_recall_fscore_support(
            test['sentiment'], pred, labels=CLASSES, average='macro', zero_division=0
        )
        rows.append([name, accuracy_score(test['sentiment'], pred), precision, recall, f1])
    results = pd.DataFrame(rows, columns=['Method', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'])
    results = results.sort_values('Macro F1', ascending=False).reset_index(drop=True)
    display(results.round(3))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    for ax, (name, pred) in zip(axes, benchmark_pred.items()):
        ConfusionMatrixDisplay.from_predictions(
            test['sentiment'], pred, labels=CLASSES, cmap='Blues', colorbar=False, ax=ax
        )
        ax.set_title(name)
    plt.show()

    target = pd.DataFrame(target_pred)
    distribution = target.apply(lambda column: column.value_counts(normalize=True)).reindex(CLASSES).fillna(0).T
    agreement = pd.DataFrame(index=target.columns, columns=target.columns, dtype=float)
    for left in target.columns:
        for right in target.columns:
            agreement.loc[left, right] = cohen_kappa_score(target[left], target[right])
    display((100 * distribution).round(1).rename_axis('Predicted sentiment share (%)'))
    display(agreement.round(3).rename_axis('Cohen’s kappa on mental-health posts'))

    best = results.iloc[0]
    blob = results.set_index('Method').loc['TextBlob', 'Macro F1']
    print(f"{best['Method']} led TweetEval with macro F1 {best['Macro F1']:.3f}. TextBlob scored {blob:.3f}.")
    print(f"On the assignment corpus, TextBlob labeled {distribution.loc['TextBlob', 'neutral']:.1%} neutral. "
          "The agreement table measures how similarly methods label the posts.")

    # Find common topics
    stop_words = sorted(ENGLISH_STOP_WORDS | {'im', 'ive', 'dont', 'doesnt', 'didnt', 'amp', 'thats', 'like', 'just', 'user', 'don', 'didn', 'doesn', 'isn', 'aren', 'won', 've', 'll', 're'})
    counter = CountVectorizer(
        stop_words=stop_words, min_df=10, max_df=0.70, max_features=6000,
        token_pattern=r'\b[a-z][a-z]+\b',
    )
    matrix = counter.fit_transform(posts)
    valid = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    lda = LatentDirichletAllocation(n_components=5, max_iter=15, learning_method='batch', random_state=SEED)
    with threadpool_limits(limits=3):
        mixtures = lda.fit_transform(matrix[valid])
    vocabulary = counter.get_feature_names_out()
    dominant = mixtures.argmax(axis=1)
    topics = pd.DataFrame({
        'Topic': np.arange(1, 6),
        'Representative terms': [', '.join(vocabulary[np.argsort(row)[-10:][::-1]]) for row in lda.components_],
        'Posts': np.bincount(dominant, minlength=5),
    })
    topics['Share'] = topics['Posts'] / len(dominant)
    topic_words = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
    term_frequency = np.asarray(matrix.sum(axis=0)).ravel()
    corpus_share = term_frequency / term_frequency.sum()
    distinctiveness = topic_words / np.sqrt(corpus_share)
    topics['Distinctive terms'] = [', '.join(vocabulary[np.argsort(row)[-5:][::-1]])
                                  for row in distinctiveness]
    with pd.option_context('display.max_colwidth', None):
        display(topics.round(3))
    topic_assignments = pd.DataFrame({
        'Post row': posts.index[valid], 'Dominant topic': dominant + 1, 'Topic probability': mixtures.max(axis=1)
    })
    display(topic_assignments.head(8).round(3))
    strongest = topics.loc[topics['Posts'].idxmax()]
    print(f"Topic {strongest['Topic']} is most common ({strongest['Share']:.1%}). Terms: {strongest['Representative terms']}.")
    print(f'Median dominant-topic probability: {np.median(mixtures.max(axis=1)):.2f}.')
    print(f'{(~valid).sum()} posts lacked terms in the filtered vocabulary.')


if __name__ == "__main__":
    main()
