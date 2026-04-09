# Phase 3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Load dataset
df = pd.read_csv('training_agent.csv') 

# We concluded that engineering features provided no signifacnt benefit, thus we remove them here
# We are using the 8 original state variables
columns_to_drop = ['action', 'next_reward', 'predicted_x', 'time_to_ground', 'tilt_worsening']
X = df.drop(columns=columns_to_drop, errors='ignore')
y = df['action']                

# Split the datasetwith 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Train the decision tree
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluation
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print(confusion_matrix(y_test, y_pred))

# Save the trained model
model_filename = 'lunar_lander_tree_model.pkl'
joblib.dump(clf, model_filename)