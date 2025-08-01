# main.py

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# Wbudowane dane: SMS SPAM + nowoczesne
def load_data():
    df_base = pd.DataFrame({
        'label': [
            'ham', 'ham', 'ham',
            'spam', 'spam', 'spam', 'spam', 'spam', 'spam'
        ],
        'message': [
            'Hey, are we still meeting at 6pm?',
            'Can you send the file before our call?',
            'Happy birthday! Hope you have a great day!',
            'WINNER! You have been selected for a free cruise. Call now!',
            'Claim your FREE gift card now! Limited offer!',
            'URGENT! Your Netflix account has been suspended. Verify now.',
            'Limited time offer: 70% off everything! Click now!',
            'Flash sale ends soon! Save 80% at best-deals.com',
            'Exclusive deal! Buy 1 get 3 free. Shop now!'
        ]
    })
    return df_base

# Trenowanie modelu
@st.cache_resource
def train_model(df):
    X = df['message']
    y = df['label']
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2), min_df=1)),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X, y)
    return pipeline, pipeline.named_steps['tfidf']

# Słowa wpływające na klasyfikację
def get_important_words(tfidf, clf, n=20):
    feature_names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]
    topn = coefs.argsort()
    return {
        'ham': [(feature_names[i], coefs[i]) for i in topn[:n]],
        'spam': [(feature_names[i], coefs[i]) for i in topn[-n:][::-1]]
    }

# Główny interfejs
def main():
    st.set_page_config(page_title="Spam Classifier", layout="centered")
    st.title("🧠 Spam Detector – wersja 2.0")
    st.write("Wpisz wiadomość SMS / e-mail, a system określi czy to SPAM czy NIE SPAM.")

    df = load_data()
    model, tfidf = train_model(df)

    # Historia
    if 'history' not in st.session_state:
        st.session_state.history = []

    msg = st.text_area("✍️ Wpisz wiadomość do analizy:")

    if st.button("📬 Klasyfikuj wiadomość"):
        proba = model.predict_proba([msg])[0]
        pred = model.predict([msg])[0]
        confidence = round(100 * max(proba), 1)
        st.subheader(f"📢 Wynik: **{pred.upper()} ({confidence}%)**")
        st.progress(confidence / 100)

        # Edukacyjnie: najważniejsze słowa z wiadomości
        tfidf_vector = tfidf.transform([msg])
        feature_names = tfidf.get_feature_names_out()
        sorted_items = tfidf_vector.toarray()[0].argsort()[::-1]
        keywords = [feature_names[i] for i in sorted_items[:3] if tfidf_vector[0, i] > 0]
        if keywords:
            st.info(f"🧠 Edukacyjnie: wiadomość zawiera słowa: {', '.join(keywords)}")

        # Heurystyka: podejrzane słowa w HAM
        if pred == "ham" and any(w in msg.lower() for w in ["offer", "shop", "discount", "limited", "%", "click", "win"]):
            st.warning("🚨 Ta wiadomość zawiera typowe słowa promocyjne. Zachowaj ostrożność mimo klasyfikacji jako NIE SPAM.")

        # Dodaj do historii
        st.session_state.history.insert(0, {'Wiadomość': msg, 'Wynik': pred, 'Pewność (%)': confidence})
        st.session_state.history = st.session_state.history[:5]

    # Historia i eksport
    if st.session_state.history:
        st.markdown("---")
        st.subheader("🕓 Historia klasyfikacji (ostatnie 5)")
        hist_df = pd.DataFrame(st.session_state.history)
        st.table(hist_df)

        csv = hist_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Pobierz historię jako CSV", data=csv, file_name='historia_klasyfikacji.csv', mime='text/csv')

    # Ważne słowa
    st.markdown("---")
    st.subheader("📊 Najważniejsze słowa dla SPAM / HAM")
    top_words = get_important_words(tfidf, model.named_steps['clf'])
    col1, col2 = st.columns(2)
    for label, col in zip(top_words, [col1, col2]):
        words, scores = zip(*top_words[label])
        with col:
            plt.figure(figsize=(5,3))
            sns.barplot(x=scores, y=words)
            plt.title(label.upper())
            st.pyplot(plt)

if __name__ == "__main__":
    main()
