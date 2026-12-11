# Welcome to the TSFEL & Human Activity Recognition Practical Session!

This practical session explores Time Series Feature Extraction using **TSFEL** and its application to Human Activity Recognition (HAR).

Through a guided hands-on notebook, you will learn how to:

- Extract statistical, temporal and spectral features from sensor signals.
- Train and evaluate Machine Learning models using the extracted features.
- Explore sensor fusion by combining information from the different sensors available.

The notebook includes practical exercises marked with `TODO` for you to complete.

You can work using one of the following environments:

- 🟡 Google Colab (recommended)
- 🟢 Local environment
- 🔵 Binder



## 🟡 Google Colab

No local installation required.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fraunhoferportugal/tsfel-tutorials/blob/docs/feup-2026-tutorial/FEUP-2026/TSFEL_FEUP_colab.ipynb)

Open the notebook and execute the cells sequentially.

> **Note:** Make your own copy of the notebook before starting, so you can complete the exercises and save your results.



## 🟢 Run Locally

### 1. Clone the tutorial branch
```bash
git clone --branch docs/feup-2026-tutorial https://github.com/fraunhoferportugal/tsfel-tutorials.git
cd tsfel-tutorials/FEUP-2026
```

### 2. Create and activate the conda environment
```bash
conda env create -f environment.yml
conda activate tsfel-tutorial-feup
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook TSFEL_FEUP.ipynb
```



## 🔵 Binder

Launch a temporary Jupyter environment directly in your browser:

[![Launch Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/fraunhoferportugal/tsfel-tutorials/docs/feup-2026-tutorial)

After launching:

1. Navigate to `FEUP-2026/`.
2. Open `TSFEL_FEUP.ipynb`.
3. Execute the notebook cells sequentially.

> **Note:** Binder sessions are temporary. Download your notebook and results before closing the session.

