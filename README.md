# Decode — Technical Jargon in Plain English

Paste any API docs, error message, or engineering spec. Get a clear plain English explanation instantly.

![Home](screenshots/home.png)

---

## What it does

Decode uses a RAG (Retrieval Augmented Generation) pipeline to explain any technical content in plain English. Paste text or upload a PDF — Decode retrieves relevant context from its knowledge base, combines it with Claude AI, and returns a structured explanation with key term definitions and real-world analogies.

**Works on:**
- API documentation and error messages
- README files and technical specs
- Docker, Git, and CLI commands
- Architecture documents and whitepapers
- Any engineering jargon

![Decoding](screenshots/decoding.png)
![Result](screenshots/result.png)

---

## How it works

```
Input (text or PDF)
      ↓
Chunk + embed with SentenceTransformers
      ↓
Query ChromaDB vector store for relevant context
      ↓
Send text + context to Claude API
      ↓
Structured plain English explanation
```

---

## Stack

| | |
|---|---|
| Backend | FastAPI, Python |
| AI | Anthropic Claude API (`claude-sonnet-4-6`) |
| RAG | ChromaDB, SentenceTransformers (`all-MiniLM-L6-v2`) |
| PDF | pdfplumber, PyPDF2 |
| Frontend | HTML, CSS, JavaScript |

---

## Setup

```bash
git clone https://github.com/shachi2511/Decode.git
cd Decode
pip install -r requirements.txt
```

Create a `.env` file:
```
ANTHROPIC_API_KEY=your_key_here
```

Run:
```bash
python app.py
```

Open `http://127.0.0.1:8000`

---

## Project Structure

```
Decode/
├── app.py              # FastAPI backend + RAG pipeline
├── requirements.txt
├── templates/
│   └── index.html      # Frontend
└── .env                # API key (not committed)
```

---

Built with the [Anthropic Claude API](https://www.anthropic.com)
