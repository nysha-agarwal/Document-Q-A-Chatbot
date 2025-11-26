from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Uncomment the following files if you're not using pipenv as your virtual environment manager
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

#Step:1 - Load raw PDF(s)
DATA_PATH = "data/"
def load_pdf_files(data):
    '''By using pypdfloader class it will 
    read .pdf files through directoryloader
    '''
    loader = DirectoryLoader(data, glob='*.pdf', loader_cls=PyPDFLoader)  
    documents = loader.load()
    return documents

documents=load_pdf_files(data=DATA_PATH)
print("Length of PDF file pages: ", len(documents))

#step 2 - Create chunks
def create_chunk(extracted_data):
    '''
    chunk_size is that how many words are store in 1 chunk & chunk_overlap is thatthe previous chunk words 
    are remains in next chunk to remains the context 
    '''
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, 
                                                   chunk_overlap=50)
    text_chunk = text_splitter.split_documents(extracted_data)
    return text_chunk

text_chunk = create_chunk(extracted_data=documents)
print("Length of text chunks ", len(text_chunk))


#step 3 - Create Vector Embeddings
def get_embedding_model():
    '''model_name = It maps sentences & paragraphs to a 384 dimensional 
    dense vector space and can be used for tasks 
    like clustering or semantic search. In this we just take the embedding model 
    '''
    
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model

embedding_model=get_embedding_model()


#step 4 - Store embeddings in FAISS(Fasebook AI Similarity Search)
#Now we are going to store the embedding model in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss" #path to store the db vector
db=FAISS.from_documents(text_chunk, embedding_model)     #from embedding_model model we store the text_chunk 
db.save_local(DB_FAISS_PATH)


