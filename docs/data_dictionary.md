# Data dictionary (SYNTHETIC data, 3,000 rows)

| CSV column | Name in code | Meaning |
|---|---|---|
| episode_id | episode | Simulated learner episode, used to group splits |
| step | step | Step in the episode |
| simulated_learner_profile | profile | 0-4, meaning not given |
| skill_level_1_to_5 | skill | 1-5 |
| selected_resource | resource | video, quiz, reading, coding |
| simulated_positive_feedback | feedback | Target, 0 or 1 |
| simulated_reward_probability | true_prob | Simulator and scoring only, never a model input |

Limitations: synthetic data; the drift scenario is invented by us; no personal data.
