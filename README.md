# IoT Guard: AI for Intrusion Detection in IoT Networks

A decision tree that detects attacks in IoT network traffic, trained on the **CICIoT2023** dataset, with a web application and a desktop application to try it.

**Online application:** https://iot-intrusion-detection-ciciot2023-bg58kd4jwbmfs52zm5973o.streamlit.app

Mini project, Master 1 Computer Security, Mohamed Seddik Ben Yahia University, Jijel (2026/2027)  
**Authors:** Kerara Kaouter, Yakoub Kawther  
**Teacher:** Lalouci Ali

## Objective

The model answers the same question at three levels of detail:

| Level | Question |
|---|---|
| 2 classes | Is this traffic normal or an attack? |
| 8 families | Which family: DDoS, DoS, Mirai, Recon, Spoofing, Web-based, BruteForce or benign? |
| 34 classes | Which exact attack? (33 attacks and benign) |

## Results

Measured on a test set of 1,100,198 rows that was not used for training or for choosing the settings.

| Level | Accuracy | Macro F1 |
|---|---|---|
| 2 classes | 99.69 % | 96.75 % |
| 8 families | 99.59 % | 87.57 % |
| 34 classes | 99.48 % | 87.99 % |

Accuracy alone is misleading here: about 97.6 % of the test rows are attacks, so always answering "attack" would already give 97.64 %. This is why we also report the macro F1.

![Confusion matrix, 8 families](figures/cm_y8_test.png)

## Project steps

| Notebook | Content |
|---|---|
| `01_cleaning.ipynb` | Removes duplicates and the rows shared between train, validation and test |
| `02_preprocessing.ipynb` | Builds the three label levels and removes two constant columns (44 features remain) |
| `03_decision_tree.ipynb` | Compares depths, entropy and Gini, and class weights on the validation set |
| `04_test_final.ipynb` | Trains the final trees, evaluates them on the test set and saves the results |

Final model: `DecisionTreeClassifier(criterion='entropy', max_depth=15, random_state=42)`

## Repository content

| Path | Content |
|---|---|
| `streamlit_app.py` | Web application |
| `app.py` | Desktop application (CustomTkinter) |
| `app_data/` | Trained models, metrics and a sample of 20,000 test rows |
| `figures/`, `tables/` | Confusion matrices, feature importance and results per class |

## Run the applications

```bash
git clone https://github.com/Kaouterkerara/iot-intrusion-detection-ciciot2023.git
cd iot-intrusion-detection-ciciot2023
pip install -r requirements.txt
```

Web application:

```bash
streamlit run streamlit_app.py
```

Desktop application:

```bash
pip install customtkinter
python app.py
```

The applications work without downloading the dataset.

## Run the notebooks

1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/himadri07/ciciot2023
2. Put `train.csv`, `validation.csv` and `test.csv` in a folder named `data/`. It is not included in this repository because of its size.
3. Run the four notebooks in order, from 01 to 04.

## Limits

- **Rare attacks remain difficult:** the 8-family tree finds about 56 % of web-based attacks and 55 % of brute force attacks.
- **False alarms:** with 2 classes, 4.11 % of normal rows are reported as attacks.
- **The `IAT` column** contains the capture date in this version of the dataset, so the model partly learned when the traffic was recorded. The next step is to train again without it.
- We trained only decision trees, on one dataset.

## Reference

E. C. P. Neto et al., "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment", *Sensors*, 23(13):5941, 2023.
