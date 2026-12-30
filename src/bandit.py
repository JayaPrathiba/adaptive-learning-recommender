"""Simple epsilon-greedy bandit on the four learning resources (SIMULATED data)."""
import random

import pandas as pd

# In Google Colab use '/content/clean.csv'
data = pd.read_csv('data/processed/clean.csv')

resources = ['video', 'quiz', 'reading', 'coding']

profile = int(input("Enter the learner profile (0-4): "))
skill = int(input("Enter the skill level (1-5): "))

student = data[(data['profile'] == profile) & (data['skill'] == skill)]
chance = student.groupby('resource')['true_prob'].first()   # hidden from the agent

total_rewards = [0, 0, 0, 0]
count = [0, 0, 0, 0]
random.seed(42)

for episode in range(1000):
    if 0 in count:                      # try each resource once
        choice = count.index(0)
    elif random.random() < 0.1:         # explore
        choice = random.randint(0, 3)
    else:                               # exploit
        averages = [total_rewards[i] / count[i] for i in range(4)]
        choice = averages.index(max(averages))

    reward = 1 if random.random() < chance[resources[choice]] else 0

    total_rewards[choice] += reward
    count[choice] += 1

print("\nTotal rewards:    ", total_rewards)
print("Selection counts: ", count)
for i in range(4):
    print(resources[i], "Average", round(total_rewards[i] / count[i], 2))
print("Most recommended:", resources[count.index(max(count))])
