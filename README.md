# Document-Q-A-Chatbot
This project is an AI-powered PDF Question-Answering Chatbot built using LangChain, FAISS, HuggingFace Embeddings, and Ollama. It extracts and embeds PDF content, enabling users to ask natural-language questions and receive accurate, context-based answers through an interactive Streamlit interface.

1. PDF Text Extraction & Cleaning
- Loads PDF files using PyPDFLoader.
- Removes unwanted text like:
- Page numbers
- Empty short lines
- “Confidential” headers
- Converts all content to clean, searchable text.

2. Smart Text Chunking
- Uses RecursiveCharacterTextSplitter for optimal chunk sizes.
- Helps maintain context while increasing retrieval accuracy.

3. Semantic Vector Search (FAISS)
- Uses HuggingFace GTE-Large model for embeddings.
- Stores document chunks in a FAISS vector index.
- Provides MMR search for diverse and relevant retrievals.

4. LLM-Powered Answers
- Integrates Ollama with the model deepseek-r1:8b.
- Custom prompt template ensures answers are given strictly from the PDF context.

5. Streamlit Chat Interface
- Clean conversational UI.
- Maintains full chat history using session_state.
- Shows user + assistant messages in real-time.
