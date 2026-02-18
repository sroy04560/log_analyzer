from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_community.document_loaders import (PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader,CSVLoader,DirectoryLoader)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from dotenv import load_dotenv
import os
load_dotenv()

model=ChatOpenAI(model="gpt-4o-mini", temperature=0.9)

embeddings = OpenAIEmbeddings()

def load_file(file_or_path):
    file=[]
    if os.path.isdir(file_or_path):
        loader=DirectoryLoader(file_or_path, glob="**/*", show_progress=True,loader_cls=PyPDFLoader,recursive=True)
        file.extend(loader.load())
    
    elif os.path.isfile(file_or_path):
        ext=os.path.splitext(file_or_path)[1].lower()

        if ext=='.pdf':
            loader=PyPDFLoader(file_or_path)
            
        elif ext=='.csv':
            loader=CSVLoader(file_or_path)
        else:
            loader=TextLoader(file_or_path,encoding='utf-8')
        
        file.extend(loader.load())
    
    else:
        raise ValueError(f"Invalid file or path: {file_or_path}")
    
    return file



def build_vactor(path_or_file):
    print("loading documents...")
    
    docs=load_file(path_or_file)
    
    if not docs:
        raise ValueError(f"No documents found in: {path_or_file}")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200,add_start_index=True)

    chunks = text_splitter.split_documents(docs)
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    return vectorstore



system_prompt = (
    "You are a helpful log / document analyzer. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer or the context doesn't contain relevant info, "
    "say so clearly. Be concise and accurate.\n\n"
    "<context>\n{context}\n</context>"
)

prompt=ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])


docs=r"D:\phone debug\bugreport\dumpstate_log.txt"

print(f"Checking file: {docs}")
if not os.path.exists(docs):
    print(f"ERROR: File does NOT exist → {docs}")
    exit(1)

def format_docs(docs):
    """Format list of Documents into a single string for context"""
    return "\n\n".join(
        f"Content:\n{doc.page_content}\n"
        f"(Source: {doc.metadata.get('source', 'unknown')}, "
        f"Page/Line: {doc.metadata.get('page', doc.metadata.get('start_index', '?'))})"
        for doc in docs
    )

vectorstore=build_vactor(docs)
retriever=vectorstore.as_retriever(search_kwargs={"k": 5})

# question_answer_chain = create_stuff_documents_chain(model=model, prompt=prompt)

rag_chain = (
    # Step 1: retrieve docs → format them as string
    {
        "context": retriever | format_docs,           # retriever → list[Document] → str
        "input": RunnablePassthrough()                # pass user question unchanged
    }
    # Step 2: format prompt with context + question
    | prompt
    # Step 3: call LLM
    | model
    # Step 4: parse output to string
    | StrOutputParser()
)

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

rag_chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

print("\nRAG chat ready! Ask questions about your documents/logs.")
print("Type 'exit' or 'quit' to stop.\n")



while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit", "q", "bye"]:
        print("Goodbye!")
        break
    
    if not user_input:
        continue

    try:
        # Modern invoke: just string in, string out
        answer = rag_chain.invoke(user_input)
        
        print("\nAI:", answer)

        if "sources" in user_input.lower() or "context" in user_input.lower():
            # If you still want sources → retrieve separately (optional)
            print("\nSources used:")
            # retrieved_docs = retriever.invoke(user_input)
            answer = rag_chain_with_history.invoke(
            user_input,
            config={"configurable": {"session_id": "user1"}}
            )
            for i, doc in enumerate(answer, 1):
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "?")
                preview = doc.page_content[:180].replace("\n", " ").strip()
                print(f"  {i}. {source} (page {page}): {preview}...")
            print()

    except Exception as e:
        print(f"Error during query: {str(e)}")