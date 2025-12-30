# 🩺 Breast Cancer Prediction System using Machine Learning

A **Streamlit-based Machine Learning web application** that predicts whether a breast tumor is **Benign** or **Malignant** using the **Breast Cancer Wisconsin (Diagnostic)** dataset from the **UCI Machine Learning Repository**.

This project demonstrates a complete **end-to-end ML pipeline** including data ingestion, preprocessing, visualization, model training, and real-time prediction via a web interface.

---

## 📌 Features

* 📊 Data loading directly from **UCI ML Repository** using `ucimlrepo`
* 🧹 Data preprocessing and feature scaling
* 🤖 Logistic Regression classification model
* 📈 Model evaluation using accuracy & confusion matrix
* 🌐 Interactive **Streamlit web app**
* 🧠 Consistent feature handling between training and inference
* 🎯 Real-time prediction with probability scores

---

## 🗂️ Project Structure

```
breast-cancer-ml/
│
├── app.py                # Streamlit web application
├── train_model.py        # Model training & evaluation script
├── model.pkl             # Trained ML model (ignored in git)
├── scaler.pkl            # Feature scaler (ignored in git)
├── features.pkl          # Feature names (ignored in git)
├── requirements.txt      # Project dependencies
├── .gitignore            # Git ignore rules
└── README.md             # Project documentation
```

---

## 📚 Dataset Information

* **Name:** Breast Cancer Wisconsin (Diagnostic)
* **Source:** UCI Machine Learning Repository
* **Dataset ID:** 17
* **Instances:** 569
* **Features:** 30 numeric features
* **Target Classes:**

  * `B` → Benign
  * `M` → Malignant

Dataset is imported programmatically using:

```python
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=17)
```

---

## ⚙️ Technologies Used

* **Python**
* **Streamlit**
* **scikit-learn**
* **pandas & numpy**
* **matplotlib & seaborn**
* **ucimlrepo**
* **joblib**

---

## 🧠 Machine Learning Pipeline

1. **Data Ingestion**
   Dataset fetched directly from the UCI ML Repository.

2. **Preprocessing**

   * Label encoding (`M → 1`, `B → 0`)
   * Feature scaling using `StandardScaler`

3. **Model Training**

   * Algorithm: **Logistic Regression**
   * Train-test split: 80% / 20%

4. **Evaluation**

   * Accuracy score
   * Confusion matrix
   * Classification report

5. **Deployment**

   * Model deployed using **Streamlit**
   * User inputs tumor measurements
   * App outputs prediction with probabilities

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/breast-cancer-ml.git
cd breast-cancer-ml
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux / macOS
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Train the Model

```bash
python train_model.py
```

This will generate:

* `model.pkl`
* `scaler.pkl`
* `features.pkl`

### 5️⃣ Run Streamlit App

```bash
streamlit run app.py
```

---

## 🎯 Prediction Output

* ✅ **Benign Tumor**
* ⚠️ **Malignant Tumor**
* 📊 Probability score for both classes

---

## 🧪 Example Use Cases

* Academic mini / final-year project
* Machine Learning demonstration
* Streamlit deployment showcase
* Healthcare ML prototype

---

## 📈 Future Enhancements

* Multiple model comparison (SVM, Random Forest, XGBoost)
* Feature importance visualization
* SHAP explainability
* Batch prediction via CSV upload
* Cloud deployment (Streamlit Cloud / Render)

---

## 🧾 License

This project is created for **educational and research purposes**.

---

## 🙌 Acknowledgements

* **UCI Machine Learning Repository**
* **scikit-learn**
* **Streamlit**
* **ucimlrepo package contributors**

---

## 👤 Author

**Atharva Khond**
DMCE, Computer Engineering Student | Machine Learning, Data Engineering Enthusiast

---
