import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
data = pd.read_csv('data/processed/clean.csv')
data['resource'] = data['resource'].map({'video': 0, 'quiz': 1, 'reading': 2, 'coding': 3})
print("original Dataset")
print(data)
x = data[['profile', 'skill', 'resource']]
y = data['feedback']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, criterion='gini', max_depth=5, random_state=42)
model.fit(x_train, y_train)
print("Model Training Completed")
y_pred = model.predict(x_test)
print("Actual Result", y_test.values)
print("Predicted Result", y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy", accuracy * 100, "%")
print("confusion_matrix")
print(confusion_matrix(y_test, y_pred))
print("Classification report")
print(classification_report(y_test, y_pred, zero_division=0))
importance = pd.DataFrame({'Features': x.columns, 'Importance': model.feature_importances_})
print("Feature Importance")
print(importance.sort_values(by='Importance', ascending=False))
profile = int(input("Enter the profile (0-4) : "))
skill = int(input("Enter the skill (1-5) : "))
resource = int(input("Enter the resource (0=video, 1=quiz, 2=reading, 3=coding) : "))
new_student = pd.DataFrame({'profile': [profile], 'skill': [skill], 'resource': [resource]})
prediction = model.predict(new_student)
probability = model.predict_proba(new_student)
print("Prediction", prediction[0])
for index, class_name in enumerate(model.classes_):
    print(class_name, "Probability", probability[0][index] * 100, "%")
