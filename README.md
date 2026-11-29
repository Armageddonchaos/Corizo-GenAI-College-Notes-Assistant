# 📚 AI-Powered College Notes Assistant

### An Intelligent Document Question-Answering System Using Retrieval-Augmented Generation (RAG)

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-red?logo=streamlit)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-green)](https://www.langchain.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Embeddings-yellow?logo=huggingface)](https://huggingface.co/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Database-ChromaDB-purple)](https://www.trychroma.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq-orange)](https://groq.com/)

**AI-Powered College Notes Assistant** is a web-based application that helps students interact with their academic documents using natural language.

Instead of manually searching through lengthy PDF notes, students can upload their documents and ask questions. The application retrieves relevant information from the uploaded content and generates context-aware answers using a Large Language Model (LLM).

The system is built using **Retrieval-Augmented Generation (RAG)**, combining semantic search with generative AI to provide document-grounded responses.

🌐 **Live Application:** https://armageddonchaoscorizo-genai-college-notes-assistant-7foikxzogv.streamlit.app/

📂 **GitHub Repository:** https://github.com/Armageddonchaos/Corizo-GenAI-College-Notes-Assistant

---

## ✨ Key Features

- **PDF Document Upload:** Upload one or multiple PDF documents.
- **Automatic Text Extraction:** Extract readable text from uploaded PDFs using PyPDF.
- **Intelligent Text Chunking:** Split extracted text into smaller overlapping chunks for efficient retrieval.
- **Semantic Search:** Retrieve relevant document content based on the meaning of a user's question.
- **Vector Embeddings:** Convert text into numerical representations using HuggingFace Sentence Transformers.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **AI-Powered Answers:** Generate natural-language responses using Groq-hosted LLMs.
- **Source References:** Display document names and page numbers associated with retrieved content.
- **Relevance Filtering:** Filter retrieved passages to reduce irrelevant answers.
- **Unsupported Question Handling:** Inform users when relevant information cannot be found in their uploaded documents.
- **Interactive Chat Interface:** Ask questions and view responses through a Streamlit web application.

---

## 🧠 How It Works – RAG Architecture

The application follows a Retrieval-Augmented Generation workflow.

### Document Processing Pipeline

1. User uploads PDF documents.
2. PyPDF extracts text from each page.
3. Recursive Character Text Splitter divides the text into manageable chunks.
4. HuggingFace generates embeddings for the chunks.
5. ChromaDB stores the embeddings along with document metadata.

### Question Answering Pipeline

1. User submits a question.
2. The question is converted into an embedding.
3. ChromaDB performs semantic similarity search.
4. Relevant document chunks are retrieved.
5. Relevance filtering removes insufficiently relevant results.
6. Retrieved context is passed to the Groq LLM.
7. The LLM generates a response grounded in the retrieved content.
8. The application displays the answer and available source references.

### Architecture Diagram

```mermaid
flowchart TD
    A[PDF Upload] --> B[PyPDF Text Extraction]
    B --> C[Text Chunking]
    C --> D[HuggingFace Embeddings]
    D --> E[(ChromaDB Vector Database)]

    F[User Question] --> G[Question Embedding]
    G --> H[Semantic Similarity Search]
    E --> H

    H --> I[Relevant Chunk Retrieval]
    I --> J[Relevance Filtering]
    J --> K[Groq LLM]
    K --> L[Generated Answer]
    L --> M[Source References]
    M --> N[Streamlit Chat Interface]
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG workflow and LLM integration |
| Groq API | Large Language Model inference |
| `openai/gpt-oss-20b` | LLM used for answer generation |
| HuggingFace Sentence Transformers | Text embedding generation |
| `all-MiniLM-L6-v2` | Embedding model |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |
| RecursiveCharacterTextSplitter | Text chunking |
| Google Colab | Development and experimentation |
| GitHub | Source code management |
| Streamlit Community Cloud | Application deployment |

---

## ⚙️ Implementation Details

| Component | Configuration |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 150 characters |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Vector Database | ChromaDB |
| Vector Collection | college_notes |
| Retrieval | Semantic similarity search |
| Retrieved Results | Top 3 chunks |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-20b |
| Temperature | 0 |

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Armageddonchaos/Corizo-GenAI-College-Notes-Assistant.git
```

### 2. Navigate to the project directory

```bash
cd Corizo-GenAI-College-Notes-Assistant
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API Key

Create a `.streamlit` folder and add a file named `secrets.toml` inside it.

Add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Obtain your API key from:

https://console.groq.com/keys

**Important:** Never upload your API key or secrets file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

---

## 📁 Project Structure

```text
Corizo-GenAI-College-Notes-Assistant/
│
├── app.py
│   └── Main Streamlit application
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── .gitignore
    └── Git ignored files and folders
```

---

## 🎯 Applications

- Academic notes question answering
- Searching lengthy lecture PDFs
- Understanding technical study materials
- Extracting information from project reports
- Document-based learning assistance
- Educational knowledge retrieval

---

## ⚠️ Current Limitations

- The application primarily supports text-based PDF documents.
- Scanned PDFs without an extractable text layer may require OCR.
- The current ChromaDB client uses in-memory storage; uploaded documents need to be processed again after the application runtime restarts.
- Answer quality depends on the relevance and readability of the uploaded documents.
- Groq API access is subject to API availability and usage limits.

---

## 🔮 Future Enhancements

- Persistent vector database storage.
- OCR support for scanned PDF documents.
- Support for DOCX and additional document formats.
- Improved document
