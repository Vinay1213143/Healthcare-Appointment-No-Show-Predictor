import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# 1. Load dataset
df = pd.read_csv(r'C:\Users\vinay\OneDrive\Desktop\ThinkQuotient Generative AI\ML\healthcare_noshow_data.csv')

X = df.drop('No_Show', axis=1)
y = df['No_Show'].map({'Yes': 1, 'No': 0})

# 2. Define numeric and categorical features
numeric_features = [
    'Patient_Age',
    'Days_Until_Appointment',
    'Previous_No_Shows',
]
categorical_features = ['Gender', 'Appointment_Type', 'SMS_Reminder_Sent']

# 3. Build preprocessing and SVM pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ]
)

model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('classifier', SVC(kernel='rbf', probability=True, random_state=42)),
    ]
)

# 4. Train-test split & training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.2%}')
print('\nClassification Report:\n', classification_report(y_test, y_pred))


# 6. Prediction helper function
def predict_noshow(
    age, gender, app_type, days_until, prev_no_shows, sms_sent
):
  input_data = pd.DataFrame([{
      'Patient_Age': age,
      'Gender': gender,
      'Appointment_Type': app_type,
      'Days_Until_Appointment': days_until,
      'Previous_No_Shows': prev_no_shows,
      'SMS_Reminder_Sent': sms_sent,
  }])
  prob = model.predict_proba(input_data)[0][1]
  prediction = 'Yes' if prob >= 0.5 else 'No'
  print(f'No-Show Prediction: {prediction} ({prob:.1%} likelihood)')


# Test with example input
predict_noshow(
    age=35,
    gender='Female',
    app_type='General Checkup',
    days_until=7,
    prev_no_shows=1,
    sms_sent='Yes',
)