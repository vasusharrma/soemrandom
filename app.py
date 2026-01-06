import streamlit as st
import pickle
import numpy as np

# Load model + vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
    body {
        background-color: #0e1117;
    }
    .main-title {
        font-size: 40px;
        font-weight: 800;
        text-align: center;
        color: #00d4ff;
        margin-bottom: 20px;
    }
    .sub-title {
        text-align: center;
        font-size: 20px;
        color: #cccccc;
    }
    .result-box {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.title("⚙️ Options")
st.sidebar.info("Customize and explore extra features!")

if st.sidebar.button("Paste Example Fake News"):
    st.session_state["news_text"] = "Government announces free flights for all citizens starting next week."

if st.sidebar.button("Paste Example Real News"):
    st.session_state["news_text"] = "The Indian government has passed a new bill to improve agricultural infrastructure."

# ---------- MAIN UI ----------
st.markdown('<div class="main-title">📰 Fake News Detection App</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Check if a news article is Real or Fake using ML</div>', unsafe_allow_html=True)
st.write("")

news_text = st.text_area("📝 Enter news text below:", 
                         value=st.session_state.get("news_text", ""),
                         height=200)

col1, col2 = st.columns([1,1])

with col1:
    check = st.button("🔍 Check News", use_container_width=True)

with col2:
    clear = st.button("🧹 Clear", use_container_width=True)

if clear:
    st.session_state["news_text"] = ""
    st.rerun()

# ---------- PREDICTION ----------
if check:
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some news text.")
    else:
        tfidf = vectorizer.transform([news_text])
        prediction = model.predict(tfidf)[0]
        proba = model.predict_proba(tfidf)[0]  # confidence

        confidence = np.max(proba) * 100

        if prediction == 1:
            st.success("✅ This news seems **REAL**")
            st.markdown(
                f"<div class='result-box' style='background:#002b36;color:#00ff9d;'>"
                f"REAL NEWS ✔️<br>Confidence: {confidence:.2f}%</div>",
                unsafe_allow_html=True
            )
        else:
            st.error("🚫 This news seems **FAKE**")
            st.markdown(
                f"<div class='result-box' style='background:#3c0000;color:#ff6b6b;'>"
                f"FAKE NEWS ❌<br>Confidence: {confidence:.2f}%</div>",
                unsafe_allow_html=True
            )

# ---------- FOOTER ----------
st.markdown("""
<hr>
<div style='text-align:center; color:gray; font-size:14px;'>
Made with ❤️ using Streamlit
</div>
""", unsafe_allow_html=True)
