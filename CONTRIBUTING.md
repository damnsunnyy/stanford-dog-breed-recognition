# Contributing

This repository studies fine-grained classification on the Stanford Dogs dataset. Keep changes reproducible and separate validation selection from the untouched official test split.

## Lightweight checks

```bash
python -m compileall -q download_stanford_dogs.py predict_stanford_dog.py train_stanford_dogs.py evaluate_stanford_dogs.py plot_stanford_dogs_results.py
python -m unittest discover -s tests -v
```

## Reproducing experiments

Install the pinned packages in `requirements.txt`, run `python download_stanford_dogs.py`, and then run the training/evaluation commands documented in the README. The dataset archives are large and are intentionally excluded from Git.

## Research integrity

- Keep the official test split untouched during model selection.
- Report single-seed results as single-seed results.
- Do not compare architectures unless training conditions are controlled.
- Record seeds, preprocessing, checkpoints, and evaluation metrics.
- Do not commit dataset archives or new large model weights without a clear reason.

## Pull requests

Describe changes to data preparation, split handling, training, evaluation, or reported metrics and include the checks performed.
