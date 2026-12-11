# 🏥 Healthcare Appointment No-Show Predictor using Machine Learning

## 📌 Project Overview

The **Healthcare Appointment No-Show Predictor** is a Machine Learning classification project that predicts whether a patient is likely to miss a scheduled medical appointment.

The model analyzes patient demographics, appointment information, previous attendance history, and SMS reminder status to estimate the probability of a no-show.

The main objective is to help healthcare organizations understand appointment attendance patterns and improve scheduling efficiency.

## 🎯 Problem Statement

Predict whether a patient will miss a scheduled appointment based on the following parameters:

- 🎂 Patient Age (0–100)
- 👤 Gender (Male/Female/Other)
- 🏥 Appointment Type (General Checkup, Specialist, Follow-up)
- 📅 Days Until Appointment (0–30)
- 📊 Previous No-Shows (0–5)
- 📩 SMS Reminder Sent (Yes/No)

## ✨ Key Features

- 🤖 Support Vector Machine (SVM) Classification
- 📊 Patient and appointment data analysis
- 🔄 Numerical and categorical data preprocessing
- 📈 Model evaluation using Accuracy and Classification Report
- 🎯 No-Show prediction (Yes/No)
- 📉 No-Show probability percentage
- ⚙️ Automated preprocessing using Scikit-learn Pipeline

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Support Vector Machine (SVM)
- StandardScaler
- OneHotEncoder
- Classification Algorithms
- Machine Learning

## 📂 Project Structure

```text
Healthcare-Appointment-No-Show-Predictor/
│
├── healthcare_noshow_data.csv
├── healthcare_noshow_predictor.py
├── README.md
```

## ⚙️ Machine Learning Workflow

1. Load the healthcare appointment dataset.
2. Separate input features and target variable.
3. Identify numerical and categorical features.
4. Apply StandardScaler to numerical features.
5. Apply OneHotEncoder to categorical features.
6. Split the dataset into training and testing sets.
7. Train the SVM classification model.
8. Evaluate model performance.
9. Predict patient no-show probability.

## 🧠 Algorithm Used

**Support Vector Machine (SVM)**

SVM is a supervised Machine Learning algorithm used for classification problems.

It identifies a decision boundary that separates different classes.

In this project:

- Class 0: Patient is expected to attend.
- Class 1: Patient is predicted to miss the appointment.

The RBF kernel is used to identify potentially non-linear patterns in the dataset.

## 📥 Example Input

| Parameter | Value |
|---|---|
| Patient Age | 35 |
| Gender | Female |
| Appointment Type | General Checkup |
| Days Until Appointment | 7 |
| Previous No-Shows | 1 |
| SMS Reminder | Yes |

## 📤 Example Output

```text
Accuracy: Model Evaluation Result

No-Show Prediction: No
No-Show Likelihood: 20%
```

*Note: The probability above is an illustrative example. Actual predictions depend on the trained model and dataset.*

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Vinay1213143/Healthcare-Appointment-No-Show-Predictor.git
```

### 2. Navigate to Project Folder

```bash
cd Healthcare-Appointment-No-Show-Predictor
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python healthcare_noshow_predictor.py
```

## 📦 Requirements

```text
pandas
numpy
scikit-learn
```

## 🎓 Learning Outcomes

- Understanding supervised Machine Learning.
- Implementing Support Vector Machine classification.
- Handling numerical and categorical features.
- Performing data preprocessing.
- Building ML pipelines.
- Evaluating classification model performance.
- Predicting probabilities using `predict_proba()`.

## 🔮 Future Enhancements

- 🌐 Develop an interactive Streamlit application.
- 📊 Visualize patient attendance patterns.
- 📈 Compare SVM with Random Forest and Logistic Regression.
- 💾 Integrate real-world healthcare appointment datasets.
- 📅 Develop an appointment scheduling analytics dashboard.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. Predictions are not medical advice and should not be used to make actual patient-care or scheduling decisions without proper validation.

## 👨‍💻 Author

**Vinay Awari**

- GitHub: [Vinay1213143](https://github.com/Vinay1213143)
- LinkedIn: [Vinay Awari](https://linkedin.com/in/vinayawari)

---

⭐ If you find this project useful, consider giving it a star!
