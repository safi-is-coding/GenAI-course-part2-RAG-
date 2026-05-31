### RAG (Retrieval-Augmented Generation) is an AI technique that combines information retrieval with large language models (LLMs) to generate more accurate and context-aware answers.

# How RAG Works

### User asks a question
Example: "Who is the main character in this book?"
### Retrieve relevant information
The system searches a knowledge base (PDFs, documents, databases, etc.) and finds the most relevant text chunks.
### Augment the prompt
The retrieved information is added to the prompt sent to the LLM.
### Generate an answer
The LLM uses the retrieved context to produce an answer grounded in the source documents.

# Why Use RAG?
    ✅ Answers questions about your own documents.
    ✅ Reduces hallucinations (made-up answers).
    ✅ Keeps information up-to-date without retraining the model.
    ✅ Enables chatbots for PDFs, company data, research papers, books, and more.

Simple Example

Suppose you upload a book to your RAG system.

Question: "What is the theme of the book?"

# RAG Process:

Retrieves relevant pages from the book.
Sends those pages along with the question to the LLM.
Generates an answer based on the book's content.

# Architecture

    User Question
        │
        ▼
    Vector Database (Chroma, FAISS, Pinecone)
        │
        ▼
    Retrieve Relevant Chunks
        │
        ▼
    Add Context to Prompt
        │
        ▼
    LLM (Groq, OpenAI, Gemini, etc.)
        │
        ▼
    Final Answer

In this project, ChromaDB stores document embeddings, Mistral Embeddings convert text into vectors, and Groq Llama 3.1 generates answers using the retrieved context. This is a classic RAG pipeline.