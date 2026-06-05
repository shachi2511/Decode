from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import anthropic
import chromadb
from chromadb.utils import embedding_functions
import os
import uuid
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Decode API")
templates = Jinja2Templates(directory="templates")

# ── Anthropic client ──────────────────────────────────────────────────────────
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-6"

# ── ChromaDB setup ────────────────────────────────────────────────────────────
chroma_client = chromadb.Client()
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="decode_kb",
    embedding_function=ef
)

# ── Preload knowledge base ────────────────────────────────────────────────────
KNOWLEDGE_BASE = [
    ("REST API", "A REST API (Representational State Transfer) is a way for software applications to communicate over the internet using standard HTTP methods like GET, POST, PUT, and DELETE. Think of it like a waiter in a restaurant — you make a request, and the API fetches or sends data back."),
    ("Authentication vs Authorization", "Authentication is proving who you are (like showing your ID). Authorization is proving what you're allowed to do (like having a VIP pass). Most APIs require both — you log in (auth) then get permissions for certain actions."),
    ("JSON", "JSON (JavaScript Object Notation) is a lightweight format for storing and sending data. It uses key-value pairs like a dictionary. Example: {\"name\": \"Alice\", \"age\": 30}. Almost every API uses JSON to send data back and forth."),
    ("HTTP Status Codes", "Status codes tell you what happened with your request. 200 = success. 201 = created. 400 = bad request (your fault). 401 = unauthorized (not logged in). 403 = forbidden (not allowed). 404 = not found. 500 = server error (their fault)."),
    ("Endpoint", "An endpoint is a specific URL where an API can be accessed. Like a door into a building — each door leads somewhere different. Example: /api/users gets all users, /api/users/123 gets user 123."),
    ("SDK", "An SDK (Software Development Kit) is a pre-built toolkit that makes using an API easier. Instead of writing raw HTTP requests, you import the SDK and call simple functions. Like using a TV remote instead of rewiring the TV."),
    ("Webhook", "A webhook is a way for an app to automatically notify your app when something happens. Instead of constantly asking 'did anything happen?', the other app pings you when it does. Like signing up for email alerts instead of constantly refreshing a page."),
    ("Rate Limiting", "Rate limiting restricts how many API requests you can make in a time period. Like a bouncer at a club — you can only enter so many times per hour. APIs do this to prevent abuse and ensure fair usage for everyone."),
    ("OAuth", "OAuth is a secure way to let apps access your data without sharing your password. When you click 'Sign in with Google', that's OAuth. The app gets a temporary token — like a day pass — instead of your actual credentials."),
    ("Docker", "Docker packages your application and all its dependencies into a container — a standardized box that runs the same everywhere. Like a shipping container that works on any ship, truck, or train regardless of what's inside."),
    ("API Key", "An API key is a unique identifier (like a password) that authenticates your requests to an API. You include it in your requests to prove you're allowed to use the API. Keep it secret — anyone with your key can make requests as you."),
    ("Async/Await", "Async/await lets your code do other things while waiting for slow operations (like network requests) to finish. Instead of freezing until a response arrives, your program can handle other tasks. Like ordering food and browsing your phone while waiting."),
    ("Middleware", "Middleware is code that runs between a request and a response — like a checkpoint. It can check authentication, log requests, modify data, or handle errors before passing along to the main logic."),
    ("GraphQL", "GraphQL is an alternative to REST APIs where you request exactly the data you need — nothing more, nothing less. Instead of getting a whole user object when you only need the name, you ask for just the name. More efficient than REST for complex data."),
    ("CI/CD", "CI/CD (Continuous Integration/Continuous Deployment) automatically tests and deploys your code whenever you push changes. Like a factory assembly line — code goes in one end, tested and deployed app comes out the other, automatically."),
    ("Vector Database", "A vector database stores data as mathematical representations (vectors/embeddings) that capture meaning. Unlike regular databases that match exact text, vector databases find semantically similar content. Used in AI apps for semantic search and RAG systems."),
    ("Embeddings", "Embeddings are numerical representations of text (or images/audio) that capture their meaning. Similar concepts end up close together in this numerical space. The word 'king' minus 'man' plus 'woman' roughly equals 'queen' in embedding space."),
    ("LLM", "A Large Language Model (LLM) is an AI trained on massive amounts of text to understand and generate human language. GPT-4, Claude, and Gemini are LLMs. They predict the most likely next word given context, producing surprisingly coherent and useful text."),
    ("Token", "In AI/LLMs, a token is a chunk of text — roughly 3-4 characters or 0.75 words. LLMs process and generate text token by token. API pricing is based on tokens — input tokens (what you send) and output tokens (what the AI generates)."),
    ("RAG", "RAG (Retrieval Augmented Generation) combines a vector database with an LLM. When you ask a question, relevant documents are retrieved from the database and given to the LLM as context, so it can answer based on your specific documents rather than general training data."),
    ("Recursion", "Recursion is when a function calls itself. It's used to solve problems that can be broken into smaller versions of the same problem. Like looking up a word in a dictionary and finding the definition uses another word you don't know — so you look that up too."),
    ("Stack vs Heap", "The stack stores temporary data for function calls (local variables, return addresses) in a strict last-in-first-out order. The heap stores dynamically allocated memory that persists longer. Stack is fast but limited; heap is larger but slower and needs manual management."),
    ("Git", "Git is a version control system that tracks changes to your code over time. Like Google Docs version history but for code. You can see what changed, when, and by whom — and revert to any previous version if something breaks."),
    ("Load Balancer", "A load balancer distributes incoming traffic across multiple servers so no single server gets overwhelmed. Like a traffic cop directing cars to different lanes. Ensures your app stays fast and available even under heavy traffic."),
    ("Cache", "A cache stores frequently accessed data temporarily so it can be retrieved faster. Like keeping a notepad of common answers instead of recalculating every time. Redis and Memcached are popular caching tools. Dramatically speeds up apps."),
]

# Add knowledge base to ChromaDB
def init_knowledge_base():
    existing = collection.count()
    if existing == 0:
        docs = [item[1] for item in KNOWLEDGE_BASE]
        ids = [f"kb_{i}" for i in range(len(KNOWLEDGE_BASE))]
        metadatas = [{"term": item[0], "source": "knowledge_base"} for item in KNOWLEDGE_BASE]
        collection.add(documents=docs, ids=ids, metadatas=metadatas)
        print(f"Loaded {len(KNOWLEDGE_BASE)} knowledge base entries")

init_knowledge_base()

# ── PDF extraction ────────────────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        import pdfplumber
        import io
        text = ""
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
        return text.strip()
    except Exception:
        try:
            import PyPDF2
            import io
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not extract PDF text: {e}")

# ── Text chunking ─────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# ── RAG retrieval ─────────────────────────────────────────────────────────────
def retrieve_context(query: str, doc_chunks_ids: list[str] = None, n_results: int = 4) -> str:
    where = None
    if doc_chunks_ids:
        where = {"chunk_id": {"$in": doc_chunks_ids}}

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count()),
        where=where if where else None
    )

    if not results["documents"] or not results["documents"][0]:
        return ""

    context_parts = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        source = meta.get("term", meta.get("source", "document"))
        context_parts.append(f"[{source}]: {doc}")

    return "\n\n".join(context_parts)

# ── Claude explanation ────────────────────────────────────────────────────────
def explain_with_claude(text: str, question: str, context: str) -> dict:
    system_prompt = """You are Decode — an expert at translating complex technical documentation, 
API docs, error messages, and engineering jargon into crystal-clear plain English.

Your explanations are:
- Simple enough for a smart non-technical person to understand
- Concrete, with real-world analogies when helpful
- Honest about complexity without being condescending
- Structured and scannable

Always respond in this exact JSON format:
{
  "summary": "One sentence plain English summary of what this is/does",
  "explanation": "2-3 paragraph clear explanation",
  "key_terms": [{"term": "...", "definition": "..."}],
  "analogy": "A real-world analogy that makes this click",
  "bottom_line": "The most important thing to understand in one sentence"
}"""

    user_content = f"""Technical text to decode:
---
{text[:3000]}
---

Relevant context from knowledge base:
---
{context}
---

User's specific question (if any): {question if question else 'Explain this in plain English'}

Respond with valid JSON only."""

    response = client.messages.create(
        model=MODEL,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
        max_tokens=1500
    )

    raw = response.content[0].text.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    import json
    try:
        return json.loads(raw)
    except Exception:
        return {
            "summary": "Here's what this means",
            "explanation": raw,
            "key_terms": [],
            "analogy": "",
            "bottom_line": ""
        }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.post("/api/decode/text")
async def decode_text(
    text: str = Form(...),
    question: str = Form(default="")
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text provided")

    context = retrieve_context(text[:500] + " " + question)
    result = explain_with_claude(text, question, context)
    return JSONResponse(result)

@app.post("/api/decode/pdf")
async def decode_pdf(
    file: UploadFile = File(...),
    question: str = Form(default="")
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    file_bytes = await file.read()
    text = extract_text_from_pdf(file_bytes)

    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from PDF")

    # Add PDF chunks to ChromaDB for this session
    chunks = chunk_text(text)
    doc_id = str(uuid.uuid4())[:8]
    chunk_ids = []

    for i, chunk in enumerate(chunks[:20]):  # limit to 20 chunks
        cid = f"pdf_{doc_id}_{i}"
        chunk_ids.append(cid)
        try:
            collection.add(
                documents=[chunk],
                ids=[cid],
                metadatas=[{"source": file.filename, "chunk_id": cid}]
            )
        except Exception:
            pass

    context = retrieve_context(question or text[:300], n_results=5)
    result = explain_with_claude(text[:3000], question, context)
    result["source"] = file.filename
    result["pages_processed"] = len(chunks)
    return JSONResponse(result)

@app.get("/api/examples")
async def get_examples():
    return JSONResponse([
        {
            "label": "API Error",
            "text": "HTTP 429 Too Many Requests: Rate limit exceeded. Retry-After: 60. X-RateLimit-Limit: 100, X-RateLimit-Remaining: 0, X-RateLimit-Reset: 1735689600"
        },
        {
            "label": "Docker Command",
            "text": "docker run -d -p 8080:80 --name my-container --env-file .env -v $(pwd)/data:/app/data --restart unless-stopped my-image:latest"
        },
        {
            "label": "Git Error",
            "text": "error: failed to push some refs to 'origin'. hint: Updates were rejected because the remote contains work that you do not have locally. Integrate the remote changes (e.g. hint: 'git pull ...') before pushing again."
        },
        {
            "label": "REST Endpoint",
            "text": "POST /api/v2/users/{user_id}/permissions Authorization: Bearer {token} Content-Type: application/json Body: {\"role\": \"admin\", \"scope\": [\"read:all\", \"write:users\"], \"expires_at\": \"2024-12-31T23:59:59Z\"}"
        },
    ])

if __name__ == "__main__":
    import uvicorn
    print("🔍 Decode — Starting...")
    print("📡 Open http://127.0.0.1:8000")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
