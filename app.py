import streamlit as st
from textblob import TextBlob
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import nltk

nltk.download('punkt_tab')
nltk.download('punkt')

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Customer Sentiment Analyzer",
    page_icon="📊",
    layout="wide"
)

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f4f7fb;
}
.title {
    font-size: 40px;
    font-weight: bold;
    color: #1e3a8a;
}
.subtitle {
    color: #64748b;
    font-size: 18px;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<p class="title">📊 Customer Sentiment Analysis</p>',
            unsafe_allow_html=True)

st.markdown(
    '<p class="subtitle">AI-powered customer feedback analysis using Natural Language Processing</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Dashboard Menu")

menu = st.sidebar.radio(
    "Choose an option",
    ["Single Review Analysis", "Bulk Analysis", "Dashboard", "About Project"]
)

st.sidebar.info(
    "This application analyzes customer opinions "
    "and classifies them into sentiment categories."
)

# ---------------- SENTIMENT FUNCTION ----------------
def analyze_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    subjectivity = analysis.sentiment.subjectivity

    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, polarity, subjectivity

# ---------------- KEYWORD FUNCTION ----------------
def extract_keywords(text):
    words = TextBlob(text).words
    stop_words = {
        "the", "is", "a", "an", "and", "or", "to",
        "of", "in", "it", "this", "that", "was", "with",
        "for", "on", "my", "very", "but"
    }

    keywords = [
        word.lower()
        for word in words
        if word.lower() not in stop_words and len(word) > 3
    ]

    return list(dict.fromkeys(keywords))[:10]

# ---------------- SINGLE ANALYSIS ----------------
if menu == "Single Review Analysis":

    st.subheader("📝 Analyze Customer Review")

    review = st.text_area(
        "Enter customer feedback",
        placeholder="Example: The product quality is excellent and delivery was fast!",
        height=150
    )

    if st.button("🔍 Analyze Review", use_container_width=True):

        if review.strip():

            sentiment, polarity, subjectivity = analyze_sentiment(review)
            keywords = extract_keywords(review)

            if sentiment == "Positive":
                st.success("😊 Positive Customer Feedback")

            elif sentiment == "Negative":
                st.error("😞 Negative Customer Feedback")

            else:
                st.warning("😐 Neutral Customer Feedback")

            col1, col2, col3 = st.columns(3)

            col1.metric("Sentiment", sentiment)
            col2.metric("Polarity", round(polarity, 3))
            col3.metric("Subjectivity", round(subjectivity, 3))

            st.subheader("📌 Key Words")
            st.write(", ".join(keywords) if keywords else "No keywords found.")

            st.progress((polarity + 1) / 2)

            st.session_state.history.append({
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Review": review,
                "Sentiment": sentiment,
                "Polarity": polarity,
                "Subjectivity": subjectivity
            })

        else:
            st.warning("Please enter a review first.")

# ---------------- BULK ANALYSIS ----------------
elif menu == "Bulk Analysis":

    st.subheader("📂 Analyze Multiple Customer Reviews")

    uploaded_file = st.file_uploader(
        "Upload CSV file containing reviews",
        type=["csv"]
    )

    if uploaded_file:

        try:
            df = pd.read_csv(uploaded_file)

            st.write("Uploaded Dataset")
            st.dataframe(df.head())

            column = st.selectbox(
                "Select the column containing reviews",
                df.columns
            )

            if st.button("Analyze All Reviews"):

                results = []

                for text in df[column].fillna("").astype(str):

                    sentiment, polarity, subjectivity = analyze_sentiment(text)

                    results.append({
                        "Review": text,
                        "Sentiment": sentiment,
                        "Polarity": polarity,
                        "Subjectivity": subjectivity
                    })

                result_df = pd.DataFrame(results)

                st.subheader("Analysis Results")
                st.dataframe(result_df, use_container_width=True)

                counts = result_df["Sentiment"].value_counts()

                st.subheader("Sentiment Distribution")

                fig, ax = plt.subplots()
                counts.plot(kind="bar", ax=ax)
                ax.set_xlabel("Sentiment")
                ax.set_ylabel("Number of Reviews")
                ax.set_title("Customer Sentiment Distribution")

                st.pyplot(fig)

                csv = result_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "📥 Download Results",
                    csv,
                    "sentiment_results.csv",
                    "text/csv"
                )

        except Exception as e:
            st.error(f"Error processing file: {e}")

# ---------------- DASHBOARD ----------------
elif menu == "Dashboard":

    st.subheader("📈 Customer Sentiment Dashboard")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        total = len(history_df)
        positive = (history_df["Sentiment"] == "Positive").sum()
        negative = (history_df["Sentiment"] == "Negative").sum()
        neutral = (history_df["Sentiment"] == "Neutral").sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total)
        col2.metric("Positive", positive)
        col3.metric("Negative", negative)
        col4.metric("Neutral", neutral)

        st.subheader("Sentiment Distribution")

        counts = history_df["Sentiment"].value_counts()

        fig, ax = plt.subplots()
        counts.plot(kind="pie", autopct="%1.1f%%", ax=ax)
        ax.set_ylabel("")

        st.pyplot(fig)

        st.subheader("Review History")
        st.dataframe(history_df, use_container_width=True)

        st.download_button(
            "Download Review History",
            history_df.to_csv(index=False).encode("utf-8"),
            "review_history.csv",
            "text/csv"
        )

        if st.button("Clear Review History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("Analyze some reviews first to see dashboard statistics.")

# ---------------- ABOUT ----------------
elif menu == "About Project":

    st.subheader("ℹ️ About This Project")

    st.write("""
    Customer Sentiment Analysis is a Natural Language Processing application
    used to identify opinions and emotions expressed in customer feedback.

    This application uses TextBlob to process text and calculate sentiment polarity
    and subjectivity.

    ### Technologies Used

    - Python
    - Streamlit
    - TextBlob
    - Pandas
    - Matplotlib
    - Natural Language Processing

    ### Applications

    - Product review analysis
    - Customer satisfaction monitoring
    - Feedback analysis
    - Business decision support
    - Online review analysis
    """)

st.divider()

st.caption("Customer Sentiment Analysis | Python NLP Project")
