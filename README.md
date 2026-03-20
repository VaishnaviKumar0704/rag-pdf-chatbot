# AI PDF Chatbot 🤖

An AI-powered PDF chatbot built using Retrieval-Augmented Generation (RAG) that allows users to interact with documents intelligently.

---

## 🚀 Features

- 📄 Upload PDF documents
- ❓ Ask questions based on the document
- 💬 Follow-up questions (chat memory)
- 🌍 General AI answers (like ChatGPT)
- 📌 PDF summarization
- 🔀 Dual mode:
  - Answer from PDF
  - General knowledge

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- FAISS (Vector Database)

---

## 🧠 How It Works

1. PDF is uploaded and split into chunks  
2. Text is converted into embeddings  
3. Stored in FAISS vector database  
4. User query retrieves relevant chunks  
5. LLM generates answer based on:
   - Retrieved content (RAG mode)
   - General knowledge (AI mode)

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-pdf-chatbot.git
cd rag-pdf-chatbot