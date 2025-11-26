from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
import os
import re
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

#to access langsmith for monitoring the model 
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
 
#Clean text function
def clean_text(text):
    lines = text.strip().splitlines()
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if re.match(r'^page\s*\d+$', line.lower()):
            continue
        if re.match(r'^\d+$', line):  #page number only
            continue
        if len(line) < 5:
            continue
        if line.lower().startswith('confidential'):
            continue
        cleaned_lines.append(line)
    return '\n'.join(cleaned_lines)

#Prompt template
template = """Based on the following context, answer the question as best as you can. 
If you can find related information, provide a helpful answer. 
Only say you cannot answer if the context is completely unrelated to the question.

Context:
{context}

Question: {question}
Answer:"""

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)

#pdf path
PDF_PATH = "ARO-User-Manual 1.pdf"  

#Load and index 
@st.cache_resource(show_spinner=True)
def load_pdf_vectorstore(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    clean_docs = []
    for doc in documents:
        cleaned = clean_text(doc.page_content.strip().lower())
        clean_docs.append(Document(page_content=cleaned, metadata=doc.metadata))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = splitter.split_documents(clean_docs)

    embedding = HuggingFaceEmbeddings(model_name="thenlper/gte-large")
    vectordb = FAISS.from_documents(chunks, embedding)
    return vectordb
    
st.title("PDF Based - QA")
# Load vectorstore into session
# if "vectorstore" not in st.session_state:
st.session_state.vectorstore = load_pdf_vectorstore(PDF_PATH)
st.success("PDF processed and ready!")

def main():
    #to create a chat history so, session_state is used to store previous msg
    if "messages" not in st.session_state:
        st.session_state.messages = []
    #it will show the msg
    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content']) 
    #chat i/p 
    query = st.chat_input("Ask a question:")

    if query:
        #display user msg
        st.chat_message('user').markdown(query)
        st.session_state.messages.append({'role':'user', 'content':query})

        retriever = st.session_state.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 2, "fetch_k": 10}
            )
        llm = Ollama(model="deepseek-r1:8b")

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt_template},
            return_source_documents=True
        )
        #get response
        response = qa_chain.invoke({"query": query})
        answer = response["result"]
        #source_document = response["source_document"]        

        #result to show 
        result = answer + "\n\n" #+ "source docs: \n"
        # for i, doc in enumerate(source_document, 1):
        #     result += f"\n source{i} : {doc.page_content[:200]}"
        
        #to display bot msg 
        st.chat_message('assistant').markdown(result)
        st.session_state.messages.append({'role':'assistant','content':result})
 
if __name__ == "__main__":
    main()

