
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def features(df):
    # turns the resource words into 0/1 columns
    x = pd.get_dummies(df[['profile', 'skill', 'resource']], columns=['resource'], dtype=int)
    columns = ['profile', 'skill', 'resource_coding', 'resource_quiz', 'resource_reading', 'resource_video']
    return x.reindex(columns=columns, fill_value=0)


def train(df):
    model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
    model.fit(features(df), df['feedback'])
    return model


def predict(model, df):
    return model.predict_proba(features(df))[:, 1]   # chance of positive feedback


# runs only when you run this file, not when the app imports it
if __name__ == "__main__":
    from src.data import load

    data = load()
    print(data)

    train_data, test_data = train_test_split(data, test_size=0.25, random_state=42, stratify=data['feedback'])
    x_test = features(test_data)
    y_test = test_data['feedback']

    model = train(train_data)
    print("Model training completed")

    y_pred = model.predict(x_test)

    print("Actual Results", y_test.values)
    print("Predicted Results:", y_pred)

    accuracy = accuracy_score(y_test, y_pred)
    print("Model Accuracy", accuracy * 100, "%")

    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("Classification Report")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(12, 7))
    plot_tree(model, feature_names=list(x_test.columns), class_names=['Negative', 'Positive'], filled=True, rounded=True)
    plt.title("Learner Feedback")
    plt.show()

    profile = int(input("Enter Learner Profile (0-4):"))
    skill = int(input("Enter Skill Level (1-5):"))
    resource = input("Enter Resource (video/quiz/reading/coding):")

    new_student = pd.DataFrame({'profile': [profile], 'skill': [skill], 'resource': [resource]})
    prediction = model.predict(features(new_student))

    if prediction[0] == 1:
        print("Positive feedback")
    else:
        print("Negative feedback")
