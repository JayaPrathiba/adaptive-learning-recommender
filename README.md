# Adaptive Learning Resource Recommender

Recommends a video, quiz, reading or coding exercise to a simulated learner and
learns from feedback (Big Bucks Innovation ML internship, brief #14).
**All data and results are simulated.**

## Features
| Feature | Where | Added by |
|---|---|---|
| Data cleaning | src/clean_data.py | main |
| Recommendation home page | app/streamlit_app.py | main |
| KNN + "Why this?" | src/models/knn.py | Member 1 |
| Logistic Regression + Model race | src/models/logreg.py | Member 2 |
| Decision Tree + Preference drift | src/models/tree.py | Member 3 |
| Random Forest + Data and comparison | src/models/forest.py | Member 4 |

## Setup
    pip install -r requirements.txt
    python -m src.clean_data
    python -m pytest
    streamlit run app/streamlit_app.py

After all four parts are merged:

    python -m src.evaluate     # results/comparison.csv and models/best_model.pkl

## Workflow
1. Never push straight to main.
2. `git checkout -b feature/<model>`, add your files, commit, push.
3. Open a pull request; another member reviews and merges it.
