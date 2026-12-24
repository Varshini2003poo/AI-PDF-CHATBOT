AI PDF Chatbot

An AI-powered PDF chatbot that allows users to upload PDF documents and ask questions about their contents. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate context-aware answers using Google's Gemini API.

Features
PDF Upload: Upload PDF documents and extract their text.
Text Chunking: Split documents into smaller sections for efficient retrieval.
Semantic Search: Retrieve relevant content using FAISS and Sentence Transformers.
Keyword Search: Use BM25 to identify relevant passages based on keywords.
Hybrid Retrieval: Combine semantic and keyword search.
Reranking: Reorder retrieved passages using a CrossEncoder model.
AI-Powered Answers: Generate answers using the Gemini API.
Source References: Display relevant PDF page numbers.
Chat History: Ask follow-up questions.

Technologies Used
Technology
Purpose
Python
Programming language
Streamlit
User interface
Gemini API
AI-generated responses
FAISS
Vector search
BM25
Keyword search
Sentence Transformers
Text embeddings
CrossEncoder
Reranking
PyPDF
PDF extraction
LangChain Text Splitters
Text chunking

How It Works
User uploads a PDF.
Text is extracted from the document.
Text is divided into smaller chunks.
Sentence Transformers generate embeddings.
FAISS and BM25 retrieve relevant chunks.
CrossEncoder reranks the results.
Relevant context is sent to Gemini.
Gemini generates an answer using the retrieved context.
Answers are displayed with PDF page references.

📂 Project Structure

AI-PDF-CHATBOT/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md

The .env file and .venv folder remain local and must not be uploaded.

💻 Installation and Setup

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project folder

cd AI-PDF-CHATBOT

3. Create a virtual environment

python -m venv .venv

4. Activate the environment (Windows)

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Configure your Gemini API key

Create a .env file and add:

GEMINI_API_KEY=your_api_key_here

Never upload your actual API key to GitHub.

7. Run the application

python -m streamlit run app.py

🔐 Security

API keys are stored in a local .env file.

The .env file is excluded from Git tracking.

Each user should configure their own API key.

🎯 Project Objective

To explore how Artificial Intelligence, Natural Language Processing, semantic search, and information retrieval can be combined to build an interactive document question-answering system.

👩‍💻 Author

V Poovarshini

AI/ML Enthusiast | Python Developer and Business Analyst

Developed as a hands-on learning project to explore RAG, hybrid information retrieval, and AI-powered applications.