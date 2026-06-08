import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Load dataset
df = pd.read_csv("data/query_dataset.csv")
print(f"Dataset loaded: {len(df)} rows")
print(f"Categories: {df['category'].unique()}")

# Split features and labels
X = df["query"]
y = df["category"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text to numbers using TF-IDF (Updated for massive dataset)
vectorizer = TfidfVectorizer(
    max_features=10000, 
    ngram_range=(1,3), 
    sublinear_tf=True
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train the model
model = LogisticRegression(C=5.0, max_iter=2000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
os.makedirs("models", exist_ok=True)
with open("models/query_classifier.pkl", "wb") as f:
    pickle.dump(model, f)
with open("models/query_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel saved to models/query_classifier.pkl")
print("Vectorizer saved to models/query_vectorizer.pkl")