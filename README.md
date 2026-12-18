# 📩 SMS Spam Classifier

A beginner-friendly, end-to-end AI & ML web application that classifies SMS/email messages as **Spam** or **Ham (Not Spam)**, built during a 5-day Inplant Training.

## 👩‍🎓 Author

| | |
|---|---|
| **Name** | DHANUSUYA B |
| **Roll No** | 25ITR022 |
| **Department** | Information Technology |

## ✨ Features

- Text cleaning (lowercase, URL handling, punctuation removal)
- TF-IDF feature extraction + Multinomial Naive Bayes classifier
- Accuracy, classification report and confusion matrix on a held-out test set
- Model saved with `joblib` and reused by the web app (no retraining on every run)
- Clean Streamlit UI with a Predict button, confidence score (%), and one-click example messages

## 🛠 Tech Stack

Python 3 · pandas · scikit-learn · Streamlit · joblib

## 📁 Folder Structure

```
sms-spam-classifier/
├── data/
│   └── spam.csv          # sample dataset (label, message)
├── models/               # created by train.py
│   ├── spam_model.joblib
│   └── vectorizer.joblib
├── app.py                # Streamlit web app
├── train.py              # model training script
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Setup & Run

```bash
# 1. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (prints accuracy, report, confusion matrix)
python train.py

# 4. Launch the web app
streamlit run app.py
```

The app opens at http://localhost:8501.

## 📊 Using the Full Kaggle Dataset

The bundled `data/spam.csv` is a small sample so the project runs immediately. For better accuracy (~97–98%):

1. Download the **SMS Spam Collection Dataset** from Kaggle (search "SMS Spam Collection Dataset" by UCI Machine Learning).
2. Rename the downloaded file to `spam.csv` and replace `data/spam.csv`.
3. Run `python train.py` again. The script automatically handles the Kaggle format (`v1`/`v2` columns, latin-1 encoding).

> Note: the accuracy on the small sample dataset is not a reliable measure, because the test set has very few messages. Use the full dataset for your final report numbers.

## 🗓 5-Day Training Breakdown

| Day | Topic | Activities |
|---|---|---|
| **Day 1** | Introduction & Setup | Overview of AI/ML, problem statement, install Python & VS Code, set up virtual environment, explore the dataset with pandas |
| **Day 2** | Data Preprocessing | Text cleaning, handling duplicates/nulls, label encoding, train-test split, TF-IDF vectorization |
| **Day 3** | Model Building | Naive Bayes theory, train `MultinomialNB`, evaluate with accuracy, classification report and confusion matrix, save model with `joblib` |
| **Day 4** | Web App Development | Learn Streamlit basics, build the UI in `app.py`, load the saved model, show prediction and confidence score, add example buttons |
| **Day 5** | Testing, Git & Report | Test with spam/ham samples, push to GitHub, prepare report/PPT with screenshots, final demo |

## 🔮 Future Improvements

- Try other models (Logistic Regression, SVM) and compare accuracy
- Add a Streamlit tab for batch CSV prediction
- Deploy on Streamlit Community Cloud

---
Developed by **DHANUSUYA B** | Roll No: 25ITR022 | Department of Information Technology
