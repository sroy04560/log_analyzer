from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import (PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader,CSVLoader,DirectoryLoader)

from dotenv import load_dotenv
import os
load_dotenv()

model=ChatOpenAI(model="gpt-4o-mini", temperature=0.9)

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


print("loading documents...")

docs=load_file("D:\\phone debug\\bugreport\\dumpstate_log.txt")

content="\n\n".join([doc.page_content for doc in docs])

if(len(content)>30000):
    content=content[:30000] + "\n\n[Content truncated due to length]"

print(f"Loaded {len(docs)} document chunks / pages. Total chars: {len(content):,}")

print("\nChat started. Type 'exit' to quit.\n")

history = []  # very basic memory

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit", "q"]:
        break
    
    if not user_input:
        continue

    messages = [
        {"role": "system", "content": "You are a helpful log analyzer. Use the provided content to answer."},
        
    ]

    messages.extend(history[-8:])  # rough approx
    
    messages.append({
        "role": "user",
        "content": f"Content (files):\n{content}\n\nQuestion: {user_input}"
    })

    response = model.invoke(messages)
    answer = response.content

    print("\nAI :", answer, "\n")
    
    # Update history
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": answer})