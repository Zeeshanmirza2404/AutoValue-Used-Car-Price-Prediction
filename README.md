# 🚗 AutoValue – Used Car Price Prediction

An end-to-end Machine Learning project that predicts the estimated resale price of used cars in the Indian automobile market based on vehicle specifications, age, usage, and other characteristics.

AutoValue provides an interactive web application built using Streamlit, allowing users to enter car details and receive an estimated resale valuation in Indian Rupees (INR).

---

## 📌 Project Overview

Buying or selling a used car can be challenging because vehicle prices depend on several factors, including brand, model, age, kilometres driven, fuel type, transmission, and engine specifications.

**AutoValue** aims to simplify this process using Machine Learning regression techniques to estimate the selling price of a used car.

### 🎯 Project Objectives

- Analyze used car pricing patterns in the Indian automobile market.
- Perform data cleaning and preprocessing.
- Identify important factors influencing car resale prices.
- Train and evaluate Machine Learning regression models.
- Develop an interactive application for real-time price estimation.

---

## 🛠️ Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory Data Analysis |
| Scikit-learn | Machine Learning and preprocessing |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |

---

## 📂 Dataset Information

**Dataset:** `cardekho_dataset.csv`

The dataset contains used car listings with vehicle specifications and selling prices.

- Total records after duplicate removal: 15,242
- Total columns: 13
- Target variable: `selling_price`

### Features

| Feature | Description |
|---|---|
| car_name | Name of the car |
| brand | Vehicle manufacturer |
| model | Car model |
| vehicle_age | Age of the vehicle |
| km_driven | Kilometres driven |
| seller_type | Type of seller |
| fuel_type | Fuel category |
| transmission_type | Transmission type |
| mileage | Vehicle mileage |
| engine | Engine capacity (CC) |
| max_power | Maximum power (BHP) |
| seats | Seating capacity |
| selling_price | Target variable (INR) |

---

## ⚙️ Machine Learning Workflow

The project follows an end-to-end Machine Learning workflow:

1. **Data Collection:** Load the used car dataset.
2. **Data Understanding:** Explore dataset structure, statistics, and data quality.
3. **Data Cleaning:** Handle duplicate records, inconsistent brand names, and invalid seating values.
4. **Exploratory Data Analysis:** Analyze vehicle characteristics and their relationship with selling prices.
5. **Feature Selection:** Separate independent variables and the target variable.
6. **Train-Test Split:** Split the dataset into 80% training and 20% testing data.
7. **Data Preprocessing:**
   - Numerical features: Median imputation and StandardScaler.
   - Categorical features: Most-frequent imputation and OneHotEncoder.
8. **Model Training:** Train Linear Regression and Random Forest Regressor.
9. **Model Evaluation:** Compare models using MAE, RMSE, and R² score.
10. **Model Deployment:** Save the selected pipeline using Joblib and integrate it with Streamlit.

---

## 🤖 Model Performance

Two regression algorithms were evaluated:

- Linear Regression
- Random Forest Regressor

### Evaluation Results

| Evaluation Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | ₹1,76,910 | ₹1,02,710 |
| RMSE | ₹5,28,846 | ₹3,21,536 |
| R² Score | 0.6553 | 0.8726 |

**Selected Model: Random Forest Regressor**

Random Forest performed better on the test dataset, achieving an R² score of approximately 0.8726.

The model was selected based on its lower Mean Absolute Error (MAE).

---

## 🌐 Application Features

AutoValue provides an interactive interface with the following features:

- Vehicle brand, car name, and model selection.
- Dependent vehicle selection to maintain consistent vehicle information.
- Vehicle age and kilometres-driven inputs.
- Engine, mileage, and maximum power specifications.
- Fuel type and transmission selection.
- Instant estimated resale price prediction.
- Vehicle specification summary.
- Indian currency formatting (₹).

---

## 📸 Application Preview

![AutoValue Dashboard](Screenshots/dashboard.png)


![Price Estimation](Screenshots/estimated-price.png)

**Link:** https://autovalue-used-car-price-prediction.streamlit.app/

---

## 🚀 Installation & Setup

Follow these steps to run AutoValue locally.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd AutoValue
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📁 Project Structure

```text
AutoValue/
│
├── app.py
├── Used_car_prediction_model.ipynb
├── cardekho_dataset.csv
├── used_car_price_pipeline.pkl
├── Screenshots/
│   ├── dashboard.png
│   └── estimated-price.png
│
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

- Predictions are based on historical training data.
- The application does not currently fetch live used-car listings.
- Actual resale prices may vary depending on vehicle condition, location, service history, ownership, and market demand.
- Prediction accuracy may vary for vehicle combinations or age ranges that are underrepresented in the training dataset.

The output should be treated as an indicative estimate rather than a guaranteed selling price.

---

## 🔮 Future Improvements

- Integrate live used-car market listings for price comparison.
- Improve prediction accuracy through hyperparameter tuning and model experimentation.
- Add location-based price estimation.
- Include vehicle condition and ownership history.
- Display an estimated resale price range.
- Deploy the application online for public access.

---
