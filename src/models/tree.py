"""Owner: Member 3."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.data import FEATURES, features, load


def train(df):
    x = features(df)
    y = df['feedback']

    model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
    model.fit(x, y)
    return model


def predict(model, df):
    x = features(df)
    return model.predict_proba(x)[:, 1]   # chance of positive feedback


# runs only when you run this file, not when the app imports it
if __name__ == "__main__":
    data = load()
    train_data, test_data = train_test_split(data, test_size=0.25, random_state=42, stratify=data['feedback'])

    model = train(train_data)
    print("Model training completed")

    y_test = test_data['feedback']
    y_pred = model.predict(features(test_data))

    print("Actual Results", y_test.values)
    print("Predicted Results:", y_pred)

    accuracy = accuracy_score(y_test, y_pred)
    print("Model Accuracy", accuracy * 100, "%")

    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("Classification Report")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(12, 7))
    plot_tree(model, feature_names=FEATURES, class_names=['Negative', 'Positive'], filled=True, rounded=True)
    plt.title("Learner Feedback")
    plt.show()

    profile = int(input("Enter Learner Profile (0-4):"))
    skill = int(input("Enter Skill Level (1-5):"))
    resource = input("Enter Resource (video/quiz/reading/coding):")

    new_student = pd.DataFrame({'profile': [profile], 'skill': [skill], 'resource': [resource]})

    if model.predict(features(new_student))[0] == 1:
        print("Positive feedback")
    else:
        print("Negative feedback")
