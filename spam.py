# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("spam_or_not_spam.csv")

# Remove missing values
data = data.dropna()

# Input and output
X = data['email']
y = data['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test model
predictions = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, predictions))

# Test custom email
email = ["Congratulations! You won a free lottery. Click here"]

email_vec = vectorizer.transform(email)

result = model.predict(email_vec)

if result[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")