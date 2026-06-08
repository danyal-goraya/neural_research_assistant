import pickle
import os

query_classifier = None
query_vectorizer = None
hallucination_detector = None
hallucination_vectorizer = None


def load_all_models():
    global query_classifier, query_vectorizer
    global hallucination_detector, hallucination_vectorizer

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with open(os.path.join(base, "models", "query_classifier.pkl"), "rb") as f:
        query_classifier = pickle.load(f)
    with open(os.path.join(base, "models", "query_vectorizer.pkl"), "rb") as f:
        query_vectorizer = pickle.load(f)
    with open(os.path.join(base, "models", "hallucination_detector.pkl"), "rb") as f:
        hallucination_detector = pickle.load(f)
    with open(os.path.join(base, "models", "hallucination_vectorizer.pkl"), "rb") as f:
        hallucination_vectorizer = pickle.load(f)

    print("All ML models loaded successfully")


# Auto-load on import
load_all_models()


def classify_query(query):
    vec = query_vectorizer.transform([query])
    category = query_classifier.predict(vec)[0]
    confidence = max(query_classifier.predict_proba(vec)[0])
    return category, round(confidence * 100, 2)


def detect_hallucination(response):
    vec = hallucination_vectorizer.transform([response])
    label = hallucination_detector.predict(vec.toarray())[0]
    proba = hallucination_detector.predict_proba(vec.toarray())[0]
    confidence = round(max(proba) * 100, 2)
    is_reliable = bool(label == 1)
    return is_reliable, confidence