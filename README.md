# UCT721 Cognitive Computing

Seven Python experiments on EEG, natural language, facial expressions, chest CT, and speech. Each assignment includes a Jupyter notebook with saved results and a standalone Python script. The [illustrated report](UCT721%20Illustrated%20Assignment%20Report.pdf) explains the methods, compares the results, and documents the limitations.

## Experiments

| Assignment | Notebook | Python script | Key result |
| --- | --- | --- | --- |
| EEG emotion classification | [1.ipynb](1.ipynb) | [Script](scripts/eeg_emotion_classification.py) | Random Forest led with 0.987 macro F1 on held-out EEG windows. |
| EEG electrode clustering | [2.ipynb](2.ipynb) | [Script](scripts/eeg_electrode_clustering.py) | K-means found two groups of 16 electrodes, with a silhouette score of 0.453. |
| Mental-health article analysis | [3.ipynb](3.ipynb) | [Script](scripts/mental_health_text_analysis.py) | The general mental-health and workplace articles had the most similar vocabulary. |
| Tweet sentiment and topic modelling | [4.ipynb](4.ipynb) | [Script](scripts/tweet_sentiment_and_topics.py) | Logistic regression led the TweetEval comparison at 0.581 macro F1. LDA found five topics in the assigned posts. |
| Facial expression classification | [5.ipynb](5.ipynb) | [Script](scripts/facial_expression_classification.py) | A CNN trained from scratch led four approaches at 0.593 macro F1 on the OAHEGA sample. |
| Chest CT classification | [6.ipynb](6.ipynb) | [Script](scripts/chest_ct_classification.py) | EfficientNet-B0 led patient-level cross-validation at 0.791 macro F1. |
| Speech emotion recognition | [7.ipynb](7.ipynb) | [Script](scripts/speech_emotion_recognition.py) | A log-mel CNN led the test split at 0.559 macro F1. Test actors were held out from training. |

## Run an experiment

Use Python 3.11 or later and run these commands from the repository root. Git LFS retrieves the included image and audio archives.

```bash
git lfs pull
python -m pip install -r requirements.txt
python scripts/eeg_emotion_classification.py
```

For an interactive run, start JupyterLab with `python -m jupyterlab` and open a numbered notebook. Both entry points use the working directory for data by default. Set `UCT721_DATA` to use a different directory. The first run may fetch source files or pretrained weights. The image, CT, and speech experiments take longer to run on a CPU.

## Included datasets

| Files | Source and terms |
| --- | --- |
| `oahega-v2-benchmark.zip` | Balanced subset of 2,880 face crops sampled from Volodymyr Kovenko and Vitalii Shevchuk's [OAHEGA v2](https://doi.org/10.17632/5ck5zz6f2c.2). The source images retain their [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) terms. |
| `spgc-stack-v3-1.npz` through `spgc-stack-v3-4.npz` | Processed stacks and acquisition metadata for 130 studies from Shahin Heidarian and colleagues' [SPGC-COVID Dataset](https://doi.org/10.6084/m9.figshare.16632397.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pipeline sampled, resized and windowed the source CT slices. |
| `ravdess.zip` and `ravdess-mel64-mfcc-v1.npz` | The [16 kHz speech release](https://doi.org/10.5281/zenodo.11063852) of Steven R. Livingstone and Frank A. Russo's [RAVDESS](https://doi.org/10.5281/zenodo.1188976), plus log-mel and MFCC features extracted for this project. The original recordings are available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). |

The other source files are available from their publishers. The notebooks and scripts can fetch [Feeling Emotions](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions), the assigned [EEG electrode CSV](https://www.kaggle.com/datasets/samnikolas/eeg-dataset), the [WHO fact sheets](https://www.who.int/news-room/fact-sheets/detail/mental-health-strengthening-our-response), and the [mental-health Twitter data](https://www.kaggle.com/datasets/infamouscoder/mental-health-social-media) with [TweetEval](https://github.com/cardiffnlp/tweeteval). If Kaggle requires sign-in, download and place `emotions.csv`, `features_raw.csv`, or `Mental-Health-Twitter.csv` in the data directory as needed.

For the optional named-video comparison in Assignment 2, obtain `s01.dat` and the video list from the [DEAP project](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html) under its [data-use agreement](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf). Place `s01.dat` and `video_list.csv` or `video_list.xlsx` in the data directory.
