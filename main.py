from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_docling.loader import DoclingLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

embedding_model = MistralAIEmbeddings()

vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs= {
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)


llm = init_chat_model("groq:llama-3.1-8b-instant")

prompt = ChatPromptTemplate.from_messages(
    [
        ('system', 
            """You are a helpful AI assistant.

            Use ONLY the provided context to answer the question.

            If the answer is not present in the context,
            say: "I could not find the answer in the document."
        """),
        ('human', 
        """Context:
            {context}

            Question:
            {question}
        """)
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    
    if query == 0:
        break
    
    docs = retriever.invoke(query)
    
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })
    
    res = llm.invoke(final_prompt)
    
    print(f"\n AI : {res.content}")