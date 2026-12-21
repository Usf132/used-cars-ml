# 🚗 Used Cars Price Prediction

<p align="center">
  <strong>A Machine Learning Project for Predicting Used Car Prices</strong>
  <br>
  Building, evaluating, and comparing multiple ML algorithms through an interactive Streamlit web application.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Models-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

---

## 📌 Project Overview

**Used Cars Price Prediction** is a Machine Learning project designed to analyze vehicle specifications and predict the estimated price category or market value of used cars.

The project implements and compares four Machine Learning algorithms, covering both regression and classification approaches.

An interactive web application built with **Streamlit** allows users to select a trained model, enter vehicle specifications, and receive predictions through a user-friendly interface.

### 🎯 Project Objectives

- Analyze and prepare used car datasets for Machine Learning.
- Apply feature engineering to improve model inputs.
- Train and evaluate multiple ML algorithms.
- Compare model performance using evaluation metrics.
- Deploy trained models through an interactive web application.

---

## 🤖 Machine Learning Models

The project includes four trained models:

| Model | Algorithm | Prediction Type |
|---|---|---|
| SVM | Support Vector Machine (SVC, RBF kernel) | Classification |
| Linear Regression | Linear Regression | Price Prediction |
| KNN | K-Nearest Neighbors | Classification |
| Decision Tree | Decision Tree | Classification |

**Note:** Linear Regression predicts a numerical price, while SVM, KNN, and Decision Tree classify vehicles into Cheap or Expensive categories based on the median training price.

---

## ⚙️ Project Workflow

The project follows a complete Machine Learning workflow:

1. **Data Preparation:** Load and prepare the cleaned used car dataset.
2. **Feature Engineering:** Generate additional features to improve model representation.
3. **Model Training:** Train four different ML algorithms.
4. **Model Evaluation:** Evaluate performance using appropriate metrics.
5. **Model Export:** Save trained models and evaluation metrics.
6. **Web Deployment:** Integrate the trained models into a Streamlit application.

### 🔍 Feature Engineering

Additional features are generated during preprocessing:

- `age`: Vehicle age.
- `log_mileage`: Log-transformed mileage.
- `miles_per_year`: Average mileage per year.
- `brand_model`: Brand and the first word of the model name.
- `full_model`: Full vehicle model identifier.

---

## 🖥️ Web Application

The project includes an interactive **Streamlit Dashboard** where users can:

- Select between four trained ML models.
- View model evaluation metrics.
- Select vehicle brand and model.
- Enter vehicle specifications.
- Configure engine, transmission, fuel type, and colors.
- Specify additional features such as Electric, Turbo, and Supercharged.
- Generate predictions instantly.

### Prediction Outputs

- **Linear Regression:** Estimated vehicle price.
- **SVM, KNN, Decision Tree:** Cheap or Expensive classification.

---

## 🗂️ Project Structure

```text
used-cars-ml/
│
├── app/
│   ├── main.py
│   └── models/
│       ├── svr_regression.pickle
│       ├── used_cars_linear_regression_model.joblib
│       ├── used_cars_knn_model.joblib
│       ├── used_cars_decision_tree_model.joblib
│       └── metrics.json
│
├── data/
│   └── cleaned_used_cars.csv
│
├── notebooks/
│   ├── svm_used_cars.ipynb
│   ├── linear_regression_used_cars.ipynb
│   ├── knn_used_cars.ipynb
│   └── decision_tree_used_cars.ipynb
│
├── src/
│   ├── train.py
│   └── used_cars_preprocessing.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Jupyter Notebook | Model development and experimentation |

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Usf132/used-cars-ml.git
```

### 2. Navigate to the Project Directory

```bash
cd used-cars-ml
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Retrain the Models (Optional)

Trained models are already included. To rebuild them:

```bash
python src/train.py
```

This script executes the four model notebooks and saves the trained models and evaluation metrics inside:

```text
app/models/
```

### 5. Run the Web Application

```bash
streamlit run app/main.py
```

Open the local URL displayed in your terminal to access the application.

---

## 📊 Model Evaluation

| Model | Accuracy | Test Split |
|---|---|---|
| Linear Regression* | 91.1% | 30% |
| SVM | 90.6% | 20% |
| Decision Tree | 88.8% | 20% |
| KNN | 88.3% | 20% |

\*Predicted prices are converted to Cheap/Expensive (R² 0.74, MAE $10,658). Scores from different test splits are not directly comparable.

The evaluation results are stored in `app/models/metrics.json`, and the Streamlit application displays the metrics of the selected model.

---

## 📁 Dataset

The application uses the cleaned dataset:

```text
data/cleaned_used_cars.csv
```

The dataset contains vehicle information such as:

- Brand and model.
- Model year and mileage.
- Horsepower and engine displacement.
- Cylinders and transmission.
- Fuel type.
- Exterior and interior colors.
- Accident history.
- Clean title information.

---

## 🔮 Future Improvements

- Add more Machine Learning algorithms.
- Improve model optimization and hyperparameter tuning.
- Add interactive data visualizations.
- Implement model comparison charts.
- Deploy the application online.
- Integrate a larger and continuously updated vehicle dataset.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <strong>Built with Python, Machine Learning & Streamlit 🚀</strong>
  <br>
  <sub>Turning vehicle data into intelligent price predictions.</sub>
</p>
