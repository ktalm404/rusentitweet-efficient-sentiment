# Efficient Russian Tweet Sentiment Classification

Final project for the NLP course, Autumn 2026.

## Task and data

Five-class sentiment/discourse classification on RuSentiTweet: negative, neutral, positive, speech, and skip. The public benchmark has 13,392 manually annotated Russian tweets. The official train/test split is retained; validation is stratified from train only.

## Result

The CPU-feasible hybrid word/character TF-IDF model with validation-only macro-F1 calibration reaches **0.5857 macro-F1**, 0.5905 accuracy, and 0.5856 weighted F1 on the 2,679-tweet official test set. The report compares this honestly with the published RuBERT reference (0.6594 macro-F1); no unsupported SotA claim is made.

## Deliverables

- **main.pdf** - final 3-page ACL-style report with related work, dataset, method, results, error analysis, limitations, and references.
- **rusentitweet-efficient-sentiment-source.zip** - complete reproducible repository: source code, tests, LaTeX report source, metrics, and confusion matrices. Download and extract it to run the project.

## Reproduction

After extracting the archive:

    python -m pip install -r requirements.txt
    python scripts/download_data.py --data-dir data/raw
    python scripts/run_experiment.py --data-dir data/raw --output-dir artifacts --seed 42

The downloader verifies SHA-256 hashes of the two official CSV splits. Raw tweet data are intentionally not redistributed in this repository.

## Method

URL and user-handle normalization; word 1-2-gram plus character 3-5-gram TF-IDF; class-balanced multinomial logistic regression; deterministic class-bias calibration selected on validation macro-F1. The archive contains the complete implementation and fixed experiment artifacts.
