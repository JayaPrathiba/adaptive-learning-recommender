import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv('data/processed/clean.csv')

print("Learning resource dataset")
print(data)

resources = ['video', 'quiz', 'reading', 'coding']


# change the text columns into number columns
def make_columns(table):
    columns = pd.DataFrame()
    for p in range(5):
        for r in resources:
            columns[f'profile{p}_{r}'] = ((table['profile'] == p) & (table['resource'] == r)).astype(int)
    for r in resources:
        columns[f'skill_{r}'] = (table['resource'] == r) * table['skill']
    columns['skill'] = table['skill']
    return columns


x = make_columns(data)
y = data['feedback']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = LogisticRegression()
model.fit(x_train_scaled, y_train)
print("model training completed")

y_pred = model.predict(x_test_scaled)

print("actual results", y_test.values)
print("predicted result:", y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("model accuracy", accuracy * 100, "%")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

profile = int(input("enter learner profile (0-4): "))
skill = int(input("enter skill level (1-5): "))

new_student = pd.DataFrame({'profile': profile, 'skill': skill, 'resource': resources})
new_student_scaled = scaler.transform(make_columns(new_student))

prediction = model.predict(new_student_scaled)
probability = model.predict_proba(new_student_scaled)

for i in range(4):
    if prediction[i] == 1:
        print(resources[i], ": positive feedback")
    else:
        print(resources[i], ": negative feedback")
    print("negative probability:", probability[i][0])
    print("positive probability:", probability[i][1])

print("Recommended resource:", resources[np.argmax(probability[:, 1])])
