import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
faq = pd.read_csv("faq.csv")

# Convert questions into vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq["Question"])

# App title
st.title("🤖 FAQ Chatbot")

st.write("Ask any question from the FAQ dataset.")

# User input
user_question = st.text_input("Enter your question")

if user_question:

    # Convert user question
    user_vector = vectorizer.transform([user_question])

    # Find similarity
    similarity = cosine_similarity(user_vector, faq_vectors)

    # Best matching question
    best_match = similarity.argmax()

    # Best answer
    answer = faq.iloc[best_match]["Answer"]

    st.subheader("Answer")

    st.success(answer)