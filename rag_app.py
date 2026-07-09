import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load environment variables from the .env file
load_dotenv()

# print(os.getenv("GOOGLE_API_KEY"))
# print(os.getenv("GROQ_API_KEY"))
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

print("Loading PDF document...")
loader = PyPDFLoader("pdf.pdf")
document = loader.load()

print(document[0].page_content)

print("Chunking text...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(document)

print(chunks[0].page_content)

# print("Creating vector database...")
# embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
# vector_db = Chroma.from_documents(
#     documents=chunks, 
#     embedding=embeddings, 
#     persist_directory="./chroma_db"
# )

# # Configure the database to act as a document retriever
# retriever = vector_db.as_retriever(search_kwargs={"k": 2})

# # Define the hidden prompt structure for the LLM
# template = """
# Use the following pieces of retrieved context to answer the question. 
# If you don't know the answer, just say that you don't know. 
# Use three sentences maximum and keep the answer concise.

# Context: {context}

# Question: {question}

# Answer:
# """
# prompt = PromptTemplate.from_template(template)

# # Initialize the free Gemini model tier
# llm = init_chat_model(
#     model="llama-3.3-70b-versatile",  # Specify your preferred Groq model
#     model_provider="groq",           # Tells LangChain to use langchain-groq under the hood
#     temperature=0.2                  # Optional: Adjust model creativity
# )

# # Helper function to stitch retrieved chunks into a single text block
# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# # Connect everything together using LangChain Expression Language (LCEL)
# rag_chain = (
#     {"context": retriever | format_docs, "question": RunnablePassthrough()}
#     | prompt
#     | llm
# )

# user_question = "What days can I work from home?"
# print(f"\nQuestion: {user_question}")

# response = rag_chain.invoke(user_question)
# print(f"Answer: {response.content}")

# # Chat with your PDF in a continuous loop
# print("\n--- PDF Chatbot Initialized ---")
# print("Type 'exit' or 'quit' to stop.")



def create_vector_database(pdf_path):

    print("Loading PDF")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print("Pages:", len(documents))


    print("Splitting chunks")

    chunks = text_splitter.split_documents(documents)

    print("Chunks:", len(chunks))


    print("Creating embeddings")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2"
    )


    print("Creating Chroma")

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )


    print("Chroma created")

    return vector_db.as_retriever()


def create_rag_chain(retriever):

    prompt = PromptTemplate.from_template(
    """
    Use the following context to answer the question.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    )


    llm = init_chat_model(
        model="llama-3.3-70b-versatile",
        model_provider="groq",
        temperature=0.2
    )
    def format_docs(docs):
        return "\n\n".join(
            doc.page_content 
            for doc in docs
        )


    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )


    return rag_chain
# while True:
#     # 1. Wait for the user to type a question
#     user_question = input("\nYour Question: ")

#     # 2. Allow the user to break the loop and close the program
#     if user_question.lower() in ['exit', 'quit']:
#         print("Shutting down chatbot. Goodbye!")
#         break

#     # 3. Send the question through our RAG chain
#     response = rag_chain.invoke(user_question)

#     # 4. Clean up the output format
#     if isinstance(response.content, list):
#         clean_answer = response.content[0]['text']
#     else:
#         clean_answer = response.content

#     # 5. Print the final answer to the console
#     print(f"Answer: {clean_answer}")





def ask_question(question):
    response = rag_chain.invoke(question)

    if isinstance(response.content, list):
        return response.content[0]["text"]

    return response.content