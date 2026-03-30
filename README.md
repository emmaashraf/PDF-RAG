# 📚 PDF Book Question Answering System
### Powered by LangChain + OpenAI GPT-4o-mini + FAISS

A RAG (Retrieval-Augmented Generation) pipeline that lets you ask questions about any PDF document and get accurate, context-aware answers.

---

## 🚀 Features

- Load and process any PDF file (local or URL)
- Intelligent document chunking with overlap
- Semantic search using FAISS vector store
- OpenAI embeddings (text-embedding-3-small)
- GPT-4o-mini powered answers
- Interactive chat mode
- Source page citations for every answer

---

## 🛠️ Tech Stack

- **Python** 3.8+
- **LangChain** — pipeline orchestration
- **OpenAI** — embeddings + LLM
- **FAISS** — vector store for semantic search
- **PyPDFLoader** — PDF ingestion
- **python-dotenv** — environment management

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/pdf-rag-qa.git
cd pdf-rag-qa

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up your API key
cp app.env.example app.env
# Add your OpenAI API key inside app.env
```

---

## 🔑 Environment Setup

Create a file called `app.env` in the root directory:

```
api_key=your_openai_api_key_here
```

> ⚠️ Never share your API key or commit it to GitHub.

---

## 📦 Requirements

```
langchain
langchain-openai
langchain-community
faiss-cpu
pypdf
python-dotenv
openai
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Interactive Mode (Chat)
```bash
python main.py
```

You will be prompted to ask questions about the PDF in a continuous chat loop. Type `exit` to quit.

### Single Query Mode
```python
from main import query_once

query_once("path/to/your.pdf", "What is the main topic of this book?")
```

---

## 🔄 How It Works

```
PDF File
   ↓
Load Pages (PyPDFLoader)
   ↓
Split into Chunks (RecursiveCharacterTextSplitter)
   ↓
Generate Embeddings (OpenAI text-embedding-3-small)
   ↓
Store in Vector DB (FAISS)
   ↓
User Question → Semantic Search → Retrieve Top 4 Chunks
   ↓
GPT-4o-mini generates answer based on context
   ↓
Answer + Source Pages
```

---

## 📁 Project Structure

```
pdf-rag-qa/
│
├── main.py              # Main application
├── app.env              # API key (not committed to GitHub)
├── app.env.example      # Example env file
├── requirements.txt     # Dependencies
└── README.md            # This file
```

---

## ⚙️ Configuration

You can customize chunking in `split_documents()`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| chunk_size | 1000 | Characters per chunk |
| chunk_overlap | 200 | Overlap between chunks |

You can customize retrieval in `create_qa_chain()`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| k | 4 | Number of chunks retrieved |
| temperature | 0 | LLM creativity (0 = precise) |
| max_tokens | 1000 | Max answer length |

---

## 📌 Notes

- The system answers **only** from the PDF content
- If the answer is not in the PDF, it will clearly say so
- Source page numbers are shown with every answer
- Uses BYOK (Bring Your Own Key) — you control API costs

---

## 👩‍💻 Author

**Eman Ashraf Elgamal**
Data Engineer & AI Developer
[GitHub](https://github.com/emmaashraf) · [LinkedIn](https://linkedin.com/in/your-profile)
