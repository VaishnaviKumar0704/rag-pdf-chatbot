from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline
import streamlit as st

st.title("AI Document Assistant 🤖")

# ---------------- SESSION MEMORY ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- PDF PROCESSING ----------------
@st.cache_resource
def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embeddings)

    return db, documents

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully ✅")

    db, documents = process_pdf("temp.pdf")

    # ---------------- MODE SELECTOR ----------------
    mode = st.selectbox(
        "Choose mode:",
        ["📄 Answer from PDF", "🌍 General knowledge"]
    )

    # ---------------- SUMMARIZE BUTTON ----------------
    if st.button("📄 Summarize PDF"):
        st.write("Summarizing... ⏳")

        pipe = pipeline("text-generation", model="distilgpt2", max_new_tokens=300)
        llm = HuggingFacePipeline(pipeline=pipe)

        full_text = " ".join([doc.page_content for doc in documents])[:2000]

        summary_prompt = f"Summarize this document:\n{full_text}"

        summary = llm.invoke(summary_prompt)

        st.write("### 📌 Summary:")
        st.write(summary)

    # ---------------- QUESTION INPUT ----------------
    query = st.text_input("Ask a question")

    if query:
        st.write("Thinking... 🤖")

        pipe = pipeline("text-generation", model="distilgpt2", max_new_tokens=200)
        llm = HuggingFacePipeline(pipeline=pipe)

        # ---------------- CHAT HISTORY CONTEXT ----------------
        history = "\n".join(
            [f"User: {q}\nAI: {a}" for q, a in st.session_state.chat_history]
        )

        # ---------------- PDF MODE ----------------
        if mode == "📄 Answer from PDF":

            prompt_template = f"""
            You are an AI assistant. Use the context from the PDF AND chat history.

            Chat History:
            {history}

            Answer ONLY from the document.
            If not found, say "I don't know".

            Context:
            {{context}}

            Question:
            {{question}}

            Answer:
            """

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            qa = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=db.as_retriever(),
                chain_type_kwargs={"prompt": PROMPT}
            )

            result = qa.run(query)

        # ---------------- GENERAL MODE ----------------
        else:
            full_query = f"{history}\nUser: {query}\nAI:"
            result = llm.invoke(full_query)

        # ---------------- SAVE TO MEMORY ----------------
        st.session_state.chat_history.append((query, result))

    # ---------------- DISPLAY CHAT ----------------
    st.write("## 💬 Chat")

    for q, a in st.session_state.chat_history:
        st.write(f"**You:** {q}")
        st.write(f"**AI:** {a}")