'''

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np
import random

# ------------------ RESPONSES ------------------
responses = {
    "greeting": ["Hello!", "Hi there!", "How can I help you?"],
    "goodbye": ["Bye!", "See you soon!"],
    "thanks": ["You're welcome!", "No problem!"],
    "identity": ["I am a chatbot created using Python."]
}

# ------------------ LOAD SAVED MODEL DATA ------------------
vocab = np.load("tfidf_vocab.npy", allow_pickle=True).item()
classes = np.load("model_classes.npy", allow_pickle=True)
coef = np.load("model_coef.npy")
intercept = np.load("model_intercept.npy")

# ------------------ REBUILD MODEL ------------------
vectorizer = TfidfVectorizer(vocabulary=vocab)
model = LogisticRegression()
model.classes_ = classes
model.coef_ = coef
model.intercept_ = intercept

# ------------------ CHAT LOOP ------------------
print("🤖 Chatbot is running (type 'quit' to exit)")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    X_test = vectorizer.transform([user_input])
    intent = model.predict(X_test)[0]
    reply = random.choice(responses[intent])

    print("Bot:", reply)

'''



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np
import random

# ------------------ Training Data ------------------
training_sentences = [
    "hi", "hello", "hey", "good morning",
    "bye", "goodbye", "see you",
    "thanks", "thank you", "thanks a lot",
    "what is your name", "who are you"
]

training_labels = [
    "greeting", "greeting", "greeting", "greeting",
    "goodbye", "goodbye", "goodbye",
    "thanks", "thanks", "thanks",
    "identity", "identity"
]

# ------------------ TF-IDF Vectorization ------------------
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(training_sentences)

# ------------------ Model ------------------
model = LogisticRegression()
model.fit(X_train, training_labels)

# ------------------ Responses ------------------
responses = {
    "greeting": ["Hello!", "Hi there!", "How can I help you?"],
    "goodbye": ["Bye!", "See you soon!"],
    "thanks": ["You're welcome!", "No problem!"],
    "identity": ["I am a chatbot created using Python."]
}

# ------------------ Chat Loop ------------------
print("🤖 Chatbot is running (type 'quit' to exit)")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    X_test = vectorizer.transform([user_input])
    intent = model.predict(X_test)[0]
    reply = random.choice(responses[intent])

    print("Bot:", reply)
