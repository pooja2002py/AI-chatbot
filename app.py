import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import base64

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── App background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* ── Title block ── */
.chat-title {
    text-align: center;
    padding: 1.4rem 0 0.4rem;
}
.chat-title h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.chat-title p {
    color: #94a3b8;
    font-size: 0.9rem;
    margin-top: 0.3rem;
}

/* ── Chat container ── */
.chat-container {
    max-width: 720px;
    margin: 0 auto;
    padding: 0 1rem 6rem;
}

/* ── Message bubbles ── */
.msg-row {
    display: flex;
    margin: 0.6rem 0;
    align-items: flex-end;
    gap: 0.5rem;
}
.msg-row.user  { flex-direction: row-reverse; }
.msg-row.bot   { flex-direction: row; }

.avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}
.avatar.bot  { background: linear-gradient(135deg, #7c3aed, #4f46e5); }
.avatar.user { background: linear-gradient(135deg, #0ea5e9, #06b6d4); }

.bubble {
    max-width: 72%;
    padding: 0.75rem 1rem;
    border-radius: 18px;
    font-size: 0.93rem;
    line-height: 1.55;
    word-break: break-word;
    box-shadow: 0 2px 12px rgba(0,0,0,0.35);
}
.bubble.bot {
    background: rgba(255,255,255,0.08);
    color: #e2e8f0;
    border-bottom-left-radius: 4px;
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.08);
}
.bubble.user {
    background: linear-gradient(135deg, #6d28d9, #4338ca);
    color: #f8fafc;
    border-bottom-right-radius: 4px;
}

/* ── Divider ── */
.divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.06);
    margin: 1rem 0;
}

/* ── Chat input override ── */
.stChatInput > div {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(167,139,250,0.35) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(10px);
}
.stChatInput textarea {
    color: #64748b !important;
    font-family: 'Inter', sans-serif !important;
}
.stChatInput textarea::placeholder { color: #64748b !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(167,139,250,0.4); border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()


# ── Knowledge base ───────────────────────────────────────────────────────────
qa_pairs = {
    "hello": "Hello! 👋 How can I help you today?",
    "hi": "Hi there! 😊 What would you like to know?",
    "what is your name": "I'm **NexBot** — an AI chatbot powered by Sentence Transformers and NLP.",
    "how are you": "Running smoothly and ready to help! 🚀 What's your question?",
    "what is machine learning": "**Machine Learning** is a branch of AI where computers learn patterns from data to make predictions or decisions — without being explicitly programmed.",
    "what is nlp": "**NLP (Natural Language Processing)** enables computers to read, understand, and generate human language. It powers chatbots, translators, and voice assistants.",
    "what is python": "**Python** is a versatile, beginner-friendly programming language widely used in data science, AI, web development, and automation.",
    "what is artificial intelligence": "**Artificial Intelligence (AI)** is the ability of machines to mimic human intelligence — including learning, reasoning, problem-solving, and understanding language.",
    "what is deep learning": "**Deep Learning** is a subset of ML that uses multi-layered neural networks to learn complex patterns — it powers image recognition, speech AI, and LLMs.",
    "what is data science": "**Data Science** combines statistics, programming, and domain knowledge to extract insights and build predictive models from large datasets.",
    "what is a chatbot": "A **chatbot** is a software program that simulates human conversation using rules, NLP, or AI to respond to user queries automatically.",
    "what is a neural network": "A **neural network** is a system of interconnected nodes inspired by the human brain, used to recognize patterns and make decisions in AI models.",
    "what is a large language model": "A **Large Language Model (LLM)** is a deep learning model trained on massive text data to understand and generate human-like language (e.g., GPT, Claude).",
    "what is computer vision": "**Computer Vision** is a field of AI that trains machines to interpret and understand visual data like images and videos.",
    "what is reinforcement learning": "**Reinforcement Learning** is an ML technique where an agent learns to make decisions by receiving rewards or penalties based on its actions.",
    "bye": "Goodbye! 👋 Feel free to come back anytime.",
    "thank you": "You're welcome! 😊 Happy to help.",
}

questions = list(qa_pairs.keys())

@st.cache_resource
def get_question_embeddings():
    return model.encode(questions)

question_embeddings = get_question_embeddings()


# ── Response logic ────────────────────────────────────────────────────────────
def chatbot_response(user_input: str) -> str:
    user_embedding = model.encode([user_input.lower().strip()])
    similarities = cosine_similarity(user_embedding, question_embeddings)
    best_idx = similarities.argmax()
    best_score = similarities[0][best_idx]
    if best_score > 0.50:
        return qa_pairs[questions[best_idx]]
    return "🤔 I'm not sure about that yet — I'm still learning! Try asking about AI, ML, or Python."


# ── Background helper (optional) ─────────────────────────────────────────────
def set_bg(image_file: str):
    try:
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>""", unsafe_allow_html=True)
    except FileNotFoundError:
        pass  # Fall back to gradient if image not found

set_bg("futuristic-robot-interacting-with-money (1).jpg")


# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="chat-title">
    <h1>🤖 NexBot — AI Chatbot</h1>
    <p>Ask me anything about AI, Data Science, or Technology!</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! 👋 I'm **NexBot**, your AI assistant. Ask me anything about AI or Data Science!"}
    ]


# ── Render messages ───────────────────────────────────────────────────────────
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    css_class = "bot" if role == "assistant" else "user"
    avatar_emoji = "🤖" if role == "assistant" else "🧑"

    st.markdown(f"""
    <div class="msg-row {css_class}">
        <div class="avatar {css_class}">{avatar_emoji}</div>
        <div class="bubble {css_class}">{content}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)


# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Type your question here…")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = chatbot_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
