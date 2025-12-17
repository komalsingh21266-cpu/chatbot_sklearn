from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

# ------------------ TRAINING DATA ------------------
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

# ------------------ TF-IDF VECTORIZATION ------------------
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(training_sentences)

# ------------------ MODEL ------------------
model = LogisticRegression()
model.fit(X_train, training_labels)

# ------------------ SAVE MODEL (WITHOUT PICKLE) ------------------
# We save learned parameters manually
np.save("tfidf_vocab.npy", vectorizer.vocabulary_)
np.save("model_classes.npy", model.classes_)
np.save("model_coef.npy", model.coef_)
np.save("model_intercept.npy", model.intercept_)

print("✅ Training completed and model saved")
