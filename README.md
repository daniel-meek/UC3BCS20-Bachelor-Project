# UC3BCS20 Bachelor Project

## About

This repository contains the code and tools developed for the bachelor project: A Framework for On-Device Anomaly Detection in IoT Networks. This work was later published at ARTIIS 2026.

The code in this repository is responsible for the training, optimization, and evaluation of the machine learning models used in anomaly detection on resource-constrained IoT devices. It uses the CICIoT2024 dataset to evaluate four model architectures: Decision Tree, Random Forest, Logistic Regression, and Feedforward Neural Network. The project uses Recursive Feature Elimination to explore the effect of feature optimization on model performance and includes a load-testing script designed for a Raspberry Pi 3B+ to measure CPU utilization and packet throughput.

## Bachelor Thesis

This repository serves primarily as Appendix A to the thesis submitted in partial fulfillment of the requirements for the Bachelor in Cyber Security at Noroff University College (2025/2026).

- **Thesis Title**: A Framework for On-Device Anomaly Detection in IoT Networks
- **Institution**: Noroff University College
- **Supervisor**: Bertram Haskins (Bertram.Haskins@noroff.no)

## ARTIIS 2026

Following the bachelor thesis, the work was rewritten into a conference paper and accepted for publication at **ARTIIS 2026**, where it was presented on November 16, 2026.

- **Paper Title**: Feature-Reduced Machine Learning for On-Device Anomaly Detection in Resource-Constrained IoT Networks
- **Authors**: Daniel Larsen Meek, Bertram Haskins
- **Conference**: ARTIIS 2026
- **Paper Link**: [Link coming soon]

***

## Appendix A - Tools

During the writing of the thesis, two programs and a handful of scripts were developed to implement the methodology. These were `/main` and `/load_test`, along with the scripts in `/helper_scripts`.

These programs and scripts come with minimal error handling, as they were built to only be used by the author. They can, and will break.

### `main`

`main.py` is the main tool used for dataset pre-processing, model training and RFE.

#### `main` Dependencies

**Third-party Libraries:**

- `pandas`
- `scikit-learn`
- `numpy`
- `matplotlib`
- `psutil`
- `pyarrow`

To quickly install the required libraries you can use:

```bash
pip install pandas scikit-learn numpy matplotlib psutil pyarrow
```

**Python Standard Libraries:**

- `os`
- `sys`
- `time`
- `argparse`
- `warnings`
- `pickle`

**Dataset:**

The script relies on the CICIoT2024 dataset found at [https://www.unb.ca/cic/datasets/iot-diad-2024.html](https://www.unb.ca/cic/datasets/iot-diad-2024.html)

#### `main` Usage

**Dataset Settings:**

- `--csv` : `str` - Path to a pre-processed dataset `.csv` file. Skips new dataset creation.
- `--path` : `str` - The root directory of the CICIoT2024 dataset files (default: `Dataset`).
- `-d`, `--dataset` : `[packet, flow]` - Select the data-subset type to use (default: `packet`).
- `-c`, `--classification` : `[binary, multiclass8, multiclass28]` - Select the classification (default: `binary`).
- `-n`, `--rows` : `int` - Total rows to sample for the dataset. (default: generates a maximum sized balanced dataset depending on the available rows for each class).

**Global Settings:**

- `--random_state` : `int` - Sets all random_state variables for reproducibility (default: `0`).

**Output & Saving Settings:**

- `--save_model` - Saves all trained models as `.pkl` files.
- `--save_report` - Saves individual model reports as `.txt` files.
- `--save_dataset` - Saves the generated working dataset as a `.csv` file.
- `--verbose_results` - Adds additional model-specific data (like tree depth, leaves, etc.) to the result.txt files.

**Model Selection:**

- `--dtc` - Use a Decision Tree Classifier.
- `--rfc` - Use a Random Forest Classifier.
- `--lrc` - Use a Logistic Regression Classifier.
- `--fnn` - Use a Feedforward Neural Network.

**Feature Selection (RFE) Settings:**

- `-r`, `--rfe` - Perform Recursive Feature Elimination (RFE) on the selected models.
- `--min_features` : `int` - The feature threshold to stop RFE (default: `1`).
- `--cut_features` : `int` - The number of features to drop per RFE iteration (default: `1`).
- `--rfe_proxy` : `[dtc, rfc, lrc]` - Selects the proxy model used to calculate feature importance for models that do not natively support it, mainly the FNN (default: `dtc`).

**Graphing Settings:**

- `--graph` - Generates and saves a `.pdf` graph of model accuracy, training time, and size versus the number of features after RFE.

The arguments used to get the results seen in the thesis and published paper were:

```bash
python .\main.py --path Dataset --dataset packet --classification multiclass8 --rows 100000 --random_state 0 --save_model --save_report --save_dataset --dtc --rfc --lrc --fnn --rfe --min_features 1 --cut_features 1 --rfe_proxy dtc --graph
```

### `load_test`

`load_test` is the tool used for load testing the models created by `main`. Written for Linux running on a Raspberry Pi 3B+.

#### `load_test` Dependencies

**Third-party Libraries:**

- `psutil`
- `numpy`
- `pandas`
- `matplotlib`

To install the required third-party libraries, you can use:

```bash
pip install psutil numpy pandas matplotlib
```

**Python Standard Libraries:**

- `time`
- `pickle`
- `argparse`
- `sys`
- `warnings`
- `os`

#### `load_test` Usage

**Target Selection:**

- `--all` - Automatically searches for and tests all `.pkl` model files in the current directory and its subdirectories.
- `--model` : `str` - Path to a single `.pkl` model file to test.

**Data & Output Settings:**

- `--data` : `str` - Path to the input `.csv` dataset.
- `--name` : `str` - Prefix for the output `.csv` results files (default: `test_results`).
- `--graph` - Generates and saves a `.png` visualization of the CPU usage and Rows/Sec throughput. *Note: Cannot be used with `--all`.*

`taskset` was used to bind the program to a single core for the results seen in the thesis and published paper:

```bash
taskset -c 0 python3 load_test.py --model dtc_load_tester.pkl --data dataset_packet_multiclass8_n10000.csv --name dtc --graph
```

### `helper_scripts`

`helper_scripts` is a collection of `.ipynb` and `.py` helper scripts used to create graphs, optimize models, and explore the CICIoT2024 dataset.

- `model_DecisionTreeClassifier.ipynb` - Scripts for testing and optimizing the Decision Tree Classifier implemented into the final project.
- `model_RandomForestClassifier.ipynb` - Scripts for testing and optimizing the Random Forest Classifier implemented into the final project.
- `model_LogisticRegression.ipynb` - Scripts for testing and optimizing the Logistic Regression Classifier implemented into the final project.
- `model_FeedforwardNeuralNetwork.ipynb` - Scripts for testing and optimizing the Feedforward Neural Network implemented into the final project.
- `model_KNearestneighbor.ipynb` - Scripts and testing for a K-Nearest Neighbour model. The model was not implemented into the final project.
- `model_XGBoost.ipynb` - Scripts and testing for an XGBoost model. The model was not implemented into the final project.
- `graphing.ipynb` - Graphing and data visualization tools.
- `dataset.ipynb` - Scripts for testing and exploring the dataset.
- `main.ipynb` - Original working notebook for the project.

***

## Changelog

### v1.2 - 16.11.2026

- Updated README to reflect the ARTIIS 2026 conference paper acceptance and presentation.
- Added publication details and reference link placeholder for the ARTIIS 2026 paper.

### v1.1 - 21.05.2026

- Updated codebase and additional tooling uploaded after thesis grading.

### v1.0 - 29.04.2026

- Initial release along with the thesis submission. Includes dataset pre-processing, model training, RFE implementation, and Raspberry Pi load testing scripts used during the thesis, along with helper scripts used to explore the CICIoT2024 dataset and optimize models.

## Author

Daniel Larsen Meek

## License

All Rights Reserved
