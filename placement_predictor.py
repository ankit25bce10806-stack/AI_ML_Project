import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = { 'CGPA': [8.5, 7.2, 9.1, 6.5, 8.8, 7.5, 5.8, 9.5, 6.2, 8.1],
         'Tech_Score': [85, 60, 90, 55, 88, 70, 45, 95, 50, 80],
        'Placed': [1, 0, 1, 0, 1, 1, 0, 1, 0, 1]}
df = pd.DataFrame(data)
cgpa_mean = df['CGPA'].mean()
cgpa_var = df['CGPA'].var()

print(f"Dataset Analysis:")
print(f"Mean CGPA: {cgpa_mean:.2f}")
print(f"CGPA Variance: {cgpa_var:.2f}")
print("-" * 30)
X = df[['CGPA', 'Tech_Score']]
y = df['Placed']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Results:")
print(f"Placement Prediction Accuracy: {accuracy * 100}%")
new_student = np.array([[7.8, 75]])
prob = model.predict_proba(new_student)[0][1]
print(f"Probability of placement for CGPA 7.8 and Tech Score 75: {prob:.2f}")
