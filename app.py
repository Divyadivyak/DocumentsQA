# ===============================
# DOCUMENT QA SYSTEM
# Beginner Friendly Version
# ===============================

from flask import Flask, request, jsonify, render_template_string
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq import Groq

# ===============================
# CONFIGURATION
# ===============================
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------------
# 🔴 Replace with your Groq API key
client = Groq(api_key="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")
# -------------------------------

# ===============================
# FUNCTION 1 — READ PDF
# ===============================
def read_pdf(filepath):
    text = ""
    reader = PdfReader(filepath)
    for page in reader.pages:
        text += page.extract_text()
    return text

# ===============================
# FUNCTION 2 — SPLIT TEXT INTO CHUNKS
# ===============================
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_text(text)

# ===============================
# FUNCTION 3 — CREATE VECTOR DATABASE
# ===============================
def create_db(chunks):
    embeddings = HuggingFaceEmbeddings()
    db = FAISS.from_texts(chunks, embeddings)
    db.save_local("vector_db")

# ===============================
# FUNCTION 4 — SEARCH RELEVANT CONTENT
# ===============================
def search_docs(query):
    embeddings = HuggingFaceEmbeddings()
    db = FAISS.load_local("vector_db", embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(query)
    return docs[0].page_content

# ===============================
# FUNCTION 5 — GENERATE AI ANSWER
# ===============================
def generate_answer(context, question):
    prompt = f"""
    Context: {context}
    Question: {question}
    Answer clearly:
    """
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ===============================
# ROUTE 1 — HOME PAGE (WEB UI)
# ===============================
HTML_PAGE = """
<h2>Document QA System</h2>

<h3>Upload PDF</h3>
<form action="/upload" method="post" enctype="multipart/form-data">
    <input type="file" name="file">
    <button type="submit">Upload</button>
</form>

<h3>Ask Question</h3>
<form action="/ask" method="post">
    <input type="text" name="question" placeholder="Enter your question">
    <button type="submit">Ask</button>
</form>
"""

@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

# ===============================
# ROUTE 2 — UPLOAD PDF
# ===============================
@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # Process PDF
    text = read_pdf(path)
    chunks = split_text(text)
    create_db(chunks)

    return "<h3>File uploaded and processed successfully!</h3><br><a href='/'>Go Back</a>"

# ===============================
# ROUTE 3 — ASK QUESTION
# ===============================
@app.route("/ask", methods=["POST"])
def ask_question():
    question = request.form["question"]

    context = search_docs(question)
    answer = generate_answer(context, question)

    return f"<h3>Answer:</h3><p>{answer}</p><br><a href='/'>Go Back</a>"

# ===============================
# RUN SERVER
# ===============================
if __name__ == "_main_":
    app.run(debug=True)