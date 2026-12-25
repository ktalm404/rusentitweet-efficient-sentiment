# Five-class sentiment classification of Russian tweets

NLP course project by Kamshat Talgatkyzy. Each message receives one label from negative, neutral, positive, speech and skip. We compare lexical features with pretrained Russian text encoders on the official RuSentiTweet test.

[Read the project report](main.pdf) · [Inspect paired test predictions](results/test_predictions.csv) · [See per-class metrics and confidence intervals](results/comparison.json)

## Results

| System | Validation macro-F1 | Test macro-F1 | Test accuracy | Test weighted F1 |
|---|---:|---:|---:|---:|
| Word TF–IDF | 0.5298 | 0.5373 | 0.5222 | 0.5255 |
| Character TF–IDF | 0.5864 | 0.5923 | 0.5808 | 0.5810 |
| Word + character TF–IDF | 0.5855 | 0.5877 | 0.5808 | 0.5808 |
| Calibrated word + character | 0.5930 | 0.5944 | 0.5972 | 0.5920 |
| RuBERT-tiny2 | 0.6188 | 0.6173 | 0.6278 | 0.6249 |
| Frozen RuBERT + SVM | 0.6431 | 0.6257 | 0.6491 | 0.6500 |
| Last-block RuBERT | 0.6650 | 0.6478 | 0.6700 | 0.6668 |
| Three-model vote | 0.6796 | 0.6552 | 0.6767 | 0.6740 |
| Released RuBERT checkpoint | — | 0.6594 | 0.6689 | 0.6675 |


All project models share 8,570 fit and 2,143 validation tweets. Evaluation uses all 2,679 official test tweets. Validation macro-F1 selects **Three-model vote**. The published RuBERT and RuRoBERTa-Large macro-F1 values are 0.6594 and 0.7229. The checkpoint evaluation runs the released RuBERT directly. It has a different training history. [Original benchmark](https://doi.org/10.7717/peerj-cs.1039) · [RuRoBERTa-Large study](https://doi.org/10.7717/peerj-cs.1181)

## Reproduce

Run these commands from the repository root with Python 3.12. This experiment used PyTorch 2.8.0 on a CPU. First execution downloads the public dataset and pretrained checkpoints. The model scripts also accept `--local-model PATH` for a local copy of the pinned Hugging Face revision.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/describe_data.py
python scripts/run_experiment.py
python scripts/contextual.py tiny --threads 4
python scripts/contextual.py transfer --threads 3
python scripts/adapt.py --threads 4
python scripts/reference.py --threads 2
python scripts/compare.py
```

The raw data are fetched from upstream commit `bb714550c20f29cdab8ed6378bae15f4790f1b6d`. The downloader checks both file hashes. The archived report recorded 0.5857 for its calibrated lexical model. This rerun on the verified files yields 0.5944. The original download hashes did not match the retrieved files. Software versions and historical file bytes may differ. Some fits reached the original SAGA iteration cap.

## Code and outputs

| Location | Contents |
|---|---|
| `scripts/`, `src/` | Download, lexical pipeline, transformer training, checkpoint evaluation and comparison |
| `results/dataset.json` | Counts, fit examples and length statistics per split |
| `results/lexical.json` | Rerun of four lexical models, also generated as `artifacts/metrics.json` |
| `results/{tiny,transfer,adapt,reference}.json` | Validation choices where applicable, test scores and per-class results |
| `results/test_predictions.csv` | One row per test tweet ID with gold label and predictions from each system |
| `results/comparison.json` | Validation-selected system, paired bootstrap intervals, class F1 and confusion matrix |
| `report/main.tex` | English report source. Compile twice with XeLaTeX |
| `tests/` | Tests for normalization, calibration and prediction-to-metric agreement. Run `python -m pip install pytest` and `python -m pytest -q` |

The public predictions contain labels and tweet IDs. Source text is loaded from the [official dataset](https://github.com/sismetanin/rusentitweet). Publication references, split details, checkpoint provenance, limitations and qualitative examples are in the report.
