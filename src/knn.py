import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv('data/processed/clean.csv')
print("Learning Resource Dataset")
print(data)

data['resource'] = data['resource'].map({'video': 0, 'quiz': 1, 'reading': 2, 'coding': 3})

x = data[['profile', 'skill', 'resource']]
y = data['feedback']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.35, random_state=42, stratify=y)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train_scaled, y_train)
print("Model training completed")

y_pred = model.predict(x_test_scaled)
print("Actual result", y_test.values)
print("Predicted result", y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy", accuracy * 100, "%")

print("Confusion matrix")
print(confusion_matrix(y_test, y_pred))

print("Classification report")
print(classification_report(y_test, y_pred, zero_division=0))

profile = int(input("Enter Learner Profile (0-4): "))
skill = int(input("Enter Skill Level (1-5): "))
resource = int(input("Enter Resource (0=video, 1=quiz, 2=reading, 3=coding): "))

new_student = pd.DataFrame({'profile': [profile], 'skill': [skill], 'resource': [resource]})
new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)

if prediction[0] == 1:
    print("Positive feedback")
else:
    print("Negative feedback")
