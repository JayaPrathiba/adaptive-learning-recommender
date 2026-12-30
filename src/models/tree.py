import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv('/content/clean.csv')
print(data)

# get_dummies turns the resource words into 0/1 columns
x = pd.get_dummies(data[['profile', 'skill', 'resource']], columns=['resource'], dtype=int)
y = data['feedback']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)

model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
model.fit(x_train, y_train)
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
plot_tree(model, feature_names=list(x.columns), class_names=['Negative', 'Positive'], filled=True, rounded=True)
plt.title("Learner Feedback")
plt.show()

profile = int(input("Enter Learner Profile (0-4):"))
skill = int(input("Enter Skill Level (1-5):"))
resource = input("Enter Resource (video/quiz/reading/coding):")

new_student = pd.DataFrame({'profile': [profile], 'skill': [skill], 'resource_' + resource: [1]})
new_student = new_student.reindex(columns=x.columns, fill_value=0)

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Positive feedback")
else:
    print("Negative feedback")
