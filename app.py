from dotenv import load_dotenv
load_dotenv()

import os
import shutil
import streamlit as st

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="📚 RAG Book Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Book Assistant")
st.markdown("Upload a PDF and ask questions about it.")

# ---------------- SESSION STATE ---------------- #

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- MODELS ---------------- #

embedding_model = MistralAIEmbeddings()

llm = init_chat_model(
    "groq:llama-3.1-8b-instant"
)

# ---------------- PDF UPLOAD ---------------- #

uploaded_file = st.sidebar.file_uploader(
    "Upload Book (PDF)",
    type=["pdf"]
)

# ---------------- VECTOR DB CREATION ---------------- #

if uploaded_file:

    os.makedirs("uploaded_files", exist_ok=True)

    pdf_path = os.path.join(
        "uploaded_files",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.sidebar.button("Create Knowledge Base"):

        with st.spinner("Processing PDF..."):

            # Clear old database
            if os.path.exists("chroma-db"):
                shutil.rmtree("chroma-db")

            # Load PDF
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            # Split Text
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            # Create Chroma DB
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory="chroma-db"
            )

        st.sidebar.success("Knowledge Base Created!")

# ---------------- LOAD VECTOR STORE ---------------- #

vectorstore = None

if os.path.exists("chroma-db"):

    vectorstore = Chroma(
        persist_directory="chroma-db",
        embedding_function=embedding_model
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

# ---------------- PROMPT ---------------- #

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say:

"I could not find the answer in the document."
"""
        ),
        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        )
    ]
)

# ---------------- CHAT HISTORY ---------------- #

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- USER QUERY ---------------- #

query = st.chat_input(
    "Ask a question about the book..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    if vectorstore is None:

        answer = "Please upload a PDF and create the knowledge base first."

    else:

        with st.spinner("Thinking..."):

            docs = retriever.invoke(query)

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "question": query
                }
            )

            response = llm.invoke(final_prompt)

            answer = response.content

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )