# Roll Number 26201324 — Machine Learning Laboratory Examination

This folder contains the three assigned practical notebooks:
- `easy.ipynb` — Multiple OLS to predict reading score from math and writing scores (20 marks).
- `moderate.ipynb` — Gaussian Naive Bayes vs tuned linear SVM for breast cancer diagnosis (35 marks).
- `hard.ipynb` — Binary logistic regression implemented with batch gradient descent for Glass Type 1/2 vs other types (45 marks).

## Required structure

```text
26201324/
├── easy.ipynb
├── moderate.ipynb
├── hard.ipynb
├── README.md
├── requirements.txt
└── data/
    ├── StudentsPerformance.csv
    ├── data.csv
    └── glass.csv
```

The CSV files are not bundled here. I retrieve the datasets from the Kaggle pages below and place them in `data/` with the exact filenames shown. This avoids redistributing dataset copies and follows the exam instruction not to upload restricted datasets.

## Dataset sources and filenames

1. Students Performance in Exams — https://www.kaggle.com/datasets/spscientist/students-performance-in-exams  
   Expected file: `data/StudentsPerformance.csv`
2. Breast Cancer Wisconsin (Diagnostic) — https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data  
   Expected file: `data/data.csv`
3. Glass Classification — https://www.kaggle.com/datasets/uciml/glass  
   Expected file: `data/glass.csv`

I download manually from Kaggle, or use the Kaggle CLI after configuring your own credentials:
```bash
pip install kaggle
kaggle datasets download -d spscientist/students-performance-in-exams -p data --unzip
kaggle datasets download -d uciml/breast-cancer-wisconsin-data -p data --unzip
kaggle datasets download -d uciml/glass -p data --unzip
```
If the downloaded CSV has a different filename, rename it to the expected filename. Do not commit Kaggle credentials.

## Environment and execution

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
I run each notebook from this folder, top to bottom, after placing the corresponding CSV under `data/`. The notebooks use `random_state=42`, hold out the test set for final evaluation, and fit data-dependent preprocessing only on training data (or within CV pipelines).

## methodological notes

- Q1 uses only math and writing scores as predictors, as prescribed. It compares multiple OLS against a training-mean baseline. It helps us compare the evaluation metrics.
- Q2 treats malignant (`M`) as the positive class, removes identifier/export columns, engineers `radius_worst - radius_mean`, and tunes linear SVM `C` by stratified CV on the training partition.
- Q3 treats Glass Type 1 or 2 as positive and all other types as negative. It uses only RI, Mg, Al and Ca, standardizes using training data, implements batch gradient descent with binary cross-entropy, compares three learning rates, and benchmarks sklearn logistic regression.
- Test metrics are generated only when you execute the notebooks with the specified datasets. No uncomputed metrics are fabricated in this submission.
