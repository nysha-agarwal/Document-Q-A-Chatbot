import os
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.chains import retrieval_qa, RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


#step1: Setup LLM (Mistral with HuggingFace)
HUGGINGFACE_TOKKEN = "Private-access-key"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

def load_llm(huggingface_repo_id):
    llm = HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        task="text-generation",          # Explicitly set the task
        temperature=0.3,                 #less teemp high accurate result 
        model_kwargs={"max_length":512},
        huggingfacehub_api_token=HUGGINGFACE_TOKKEN
    )
    return llm 


#step2: Connect LLM with FAISS and Create Chain 
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer. 
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""

def set_custom_prompt(custom_prompt_template):
        prompt= PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
        return prompt

#Load Database
#through embedding db our model is load 
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if not os.path.exists(DB_FAISS_PATH):
    raise FileNotFoundError(f"FAISS database not found at {DB_FAISS_PATH}. Ensure it's created before loading.")

db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)


#Create a Quesion/Answer Chain 
qa_chain = RetrievalQA.from_chain_type(
      llm=load_llm(HUGGINGFACE_REPO_ID),
      chain_type="stuff",
      retriever=db.as_retriever(search_kwargs={'k':3}), #top 3 documents retieve from the millions of docs/page ...like similarity search 
      return_source_documents=True,
      chain_type_kwargs={'prompt':set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)} 
)

#Chain Invoke that means active the chain with single query 
user_query= input("Write Query Here: ")
response = qa_chain.invoke({'query': user_query})

print("RESULT:", response["result"])
print("SOURCE DOCUMENTS: ",response["source_documents"])