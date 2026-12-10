import string
import tkinter as tk
from tkinter.scrolledtext import ScrolledText

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for package in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(package, quiet=True)

FAQS = [
    ("What are your working hours?", "We are open Monday to Saturday, 9 AM to 6 PM."),
    ("How can I track my order?", "Use the tracking link sent to your email or SMS after dispatch."),
    ("What payment methods do you accept?", "We accept credit/debit cards, bank transfer and cash on delivery."),
    ("How long does delivery take?", "Delivery takes 3 to 5 working days inside the city and 5 to 7 days elsewhere."),
    ("Can I return a product?", "Yes, products can be returned within 7 days if unused and in original packaging."),
    ("How do I get a refund?", "Refunds are processed within 5 to 7 working days after we receive the returned item."),
    ("How can I contact customer support?", "Email support@example.com or call our helpline during working hours."),
    ("Do you deliver internationally?", "Currently we deliver only within Pakistan."),
    ("How do I reset my password?", "Click Forgot Password on the login page and follow the email instructions."),
    ("Can I change my delivery address?", "Yes, contact support before the order is dispatched to change the address."),
    ("Do you offer discounts?", "Yes, subscribe to our newsletter to receive discount codes and seasonal offers."),
    ("How do I cancel my order?", "Orders can be cancelled from your account page before they are shipped."),
]

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)


questions = [q for q, _ in FAQS]
answers = [a for _, a in FAQS]

vectorizer = TfidfVectorizer(preprocessor=preprocess)
faq_matrix = vectorizer.fit_transform(questions)


def get_answer(user_text):
    vector = vectorizer.transform([user_text])
    scores = cosine_similarity(vector, faq_matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.2:
        return "Sorry, I could not find a matching answer. Please contact support."
    return answers[best]


def send(event=None):
    text = entry.get().strip()
    if not text:
        return
    entry.delete(0, tk.END)
    chat.config(state="normal")
    chat.insert(tk.END, "You: " + text + "\n", "user")
    chat.insert(tk.END, "Bot: " + get_answer(text) + "\n\n", "bot")
    chat.config(state="disabled")
    chat.see(tk.END)


root = tk.Tk()
root.title("FAQ Chatbot")
root.geometry("520x560")

chat = ScrolledText(root, wrap="word", state="disabled", font=("Arial", 11))
chat.tag_config("user", foreground="#0b57d0")
chat.tag_config("bot", foreground="#1a7f37")
chat.pack(fill="both", expand=True, padx=10, pady=10)

bottom = tk.Frame(root)
bottom.pack(fill="x", padx=10, pady=(0, 10))

entry = tk.Entry(bottom, font=("Arial", 11))
entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
entry.bind("<Return>", send)
tk.Button(bottom, text="Send", command=send).pack(side="right")

entry.focus()
root.mainloop()
