# 🎓 Student Performance Prediction System

A Python desktop application that analyses student data and predicts grades using Machine Learning, with a Tkinter dashboard.

## ✨ Features

- Login screen
- Student lookup by ID
- Grade and score prediction for a new student
- Automatic data cleaning
- Analytics: grade dashboard, performance chart, confusion matrix, model accuracy comparison, topper, regression chart and cleaning report

## 🛠️ Tech Stack

Python, Tkinter, Pandas, NumPy, Matplotlib, Scikit-learn

## 📊 Data Cleaning

The raw data had 24,999 rows. After removing 10,000 duplicate rows, 14,999 rows remained.

## 🤖 Models

**Input features:** attendance, study hours, math, science and English scores

| Model (grade classification) | Accuracy |
|---|---|
| Random Forest | 76.6% |
| Logistic Regression | 71.3% |
| Decision Tree | 66.9% |

Linear Regression predicts the overall score. Its R² is 1.0 because the target is the average of the three subject scores, which are also inputs.

## 🚀 How to Run

1. Download or clone this repository.
2. Keep `student_Performance.csv` in the same folder as the code.
3. Install the libraries:

   ```
   pip install pandas numpy matplotlib scikit-learn
   ```

4. Run the app:

   ```
   python "student performance.py"
   ```

5. Demo login: username `admin`, password `1234`

## 👩‍💻 Author

**Jaya Mishra
