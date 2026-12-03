"""Compare vocabulary across WHO mental-health articles."""


def main():
    # Collect the articles
    from collections import Counter
    import re
    import unicodedata
    from urllib.parse import urljoin

    from bs4 import BeautifulSoup
    from IPython.display import display
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    from pathlib import Path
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

    base_url = 'https://www.who.int/news-room/fact-sheets/detail/'
    slugs = {
        'Mental health': 'mental-health-strengthening-our-response',
        'Depression': 'depression',
        'Anxiety': 'anxiety-disorders',
        'Adolescents': 'adolescent-mental-health',
        'Workplaces': 'mental-health-at-work',
    }
    documents = []
    for name, slug in slugs.items():
        url = urljoin(base_url, slug)
        html = download(url, f'who-{slug}.html').read_bytes()
        page = BeautifulSoup(html, 'html.parser')
        article = page.select_one('.sf-detail-body-wrapper')
        if article is None:
            raise ValueError(f'Article body unavailable at {url}')
        for section in article.select('script, style, nav, .sf-related-content'):
            section.decompose()
        blocks = []
        for element in article.find_all(['h2', 'h3', 'h4', 'p', 'li']):
            if element.find_parent('li') is not None:
                continue
            cleaned = element.get_text(' ', strip=True)
            if cleaned.rstrip(':').casefold() in {'references', 'sources'} or re.match(r'^\(\d+\)\s+', cleaned):
                break
            if element.name == 'li' and element.find_parent('ol') and cleaned.startswith('World employment and social outlook'):
                break
            if cleaned:
                blocks.append(cleaned)
        if len(blocks) < 5:
            raise ValueError(f'Unexpected article structure at {url}')
        documents.append({'Article': name, 'Source': url, 'blocks': list(dict.fromkeys(blocks))})
    corpus = pd.DataFrame(documents).set_index('Article')
    display(corpus[['Source']].style.format({'Source': lambda value: f'<a href="{value}">WHO fact sheet</a>'}))

    # Clean and count the words
    def tokenize(block):
        normalized = unicodedata.normalize('NFKC', block).casefold()
        return re.findall(r"[a-z]+(?:'[a-z]+)?", normalized)

    def keep(word):
        return len(word) >= 2 and word not in ENGLISH_STOP_WORDS

    corpus['raw_tokens'] = corpus['blocks'].map(lambda blocks: [tokenize(block) for block in blocks])
    corpus['tokens'] = corpus['raw_tokens'].map(lambda rows: [word for row in rows for word in row if keep(word)])
    corpus['Raw words'] = corpus['raw_tokens'].map(lambda rows: sum(map(len, rows)))
    corpus['Retained words'] = corpus['tokens'].map(len)
    corpus['Distinct words'] = corpus['tokens'].map(lambda words: len(set(words)))
    corpus['Lexical diversity'] = corpus['Distinct words'] / corpus['Retained words']
    display(corpus[['Raw words', 'Retained words', 'Distinct words', 'Lexical diversity']].round(3))

    unigrams = Counter(word for words in corpus['tokens'] for word in words)
    bigrams = Counter(
        (left, right) for rows in corpus['raw_tokens'] for row in rows
        for left, right in zip(row, row[1:]) if keep(left) and keep(right)
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, counts, title in zip(axes, [unigrams, bigrams], ['Most frequent words', 'Most frequent adjacent word pairs']):
        top = counts.most_common(12)[::-1]
        names = [' '.join(item) if isinstance(item, tuple) else item for item, _ in top]
        ax.barh(names, [count for _, count in top], color='#346a75')
        ax.set(xlabel='Corpus count', title=title)
    fig.tight_layout()
    plt.show()

    # Compare the articles
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    weighted = vectorizer.fit_transform(corpus['tokens'].map(' '.join))
    vocab = vectorizer.get_feature_names_out()
    top_terms = {}
    for i, name in enumerate(corpus.index):
        row = weighted.getrow(i)
        top_terms[name] = vocab[row.indices[np.argsort(row.data)[::-1][:6]]].tolist()
    display(pd.Series({name: ', '.join(terms) for name, terms in top_terms.items()},
                      name='Highest TF–IDF words').to_frame())

    similarity = cosine_similarity(weighted)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(similarity, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(len(corpus)), corpus.index, rotation=30, ha='right')
    ax.set_yticks(range(len(corpus)), corpus.index)
    for (i, j), value in np.ndenumerate(similarity):
        ax.text(j, i, f'{value:.2f}', ha='center', va='center', color='white' if value > 0.6 else '#16324a')
    fig.colorbar(image, ax=ax, label='Cosine similarity')
    ax.set_title('Similarity between article vocabularies')
    fig.tight_layout()
    plt.show()

    pairs = [(similarity[i, j], corpus.index[i], corpus.index[j])
             for i in range(len(corpus)) for j in range(i)]
    closest, left, right = max(pairs)
    furthest, other_left, other_right = min(pairs)
    print(f'Closest pair: {left} and {right} ({closest:.2f}).')
    print(f'Least similar pair: {other_left} and {other_right} ({furthest:.2f}).')
    print('Most frequent words:', ', '.join(f'{word} ({count})' for word, count in unigrams.most_common(4)))


if __name__ == "__main__":
    main()
