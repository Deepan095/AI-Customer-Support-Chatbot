# AI Customer Support Chatbot

An AI-powered customer support chatbot built for a fictional technology company called **TechNova**.

This project demonstrates a practical customer-support RAG system using **FAISS, GPT-based reranking, Neo4j, conversation memory, NeMo Guardrails, DeepEval, FastAPI, Streamlit, Docker, Traefik, and HTTPS deployment**.

## 🌐 Live Demo

**https://dc095.tech**

> TechNova is a fictional company. The policies and product information in the knowledge base are sample data created for learning and demonstration.

---

## 📌 Project Overview

The chatbot answers customer questions using the TechNova knowledge base instead of relying on unrestricted model knowledge.

It supports questions related to:

- Domestic and international shipping
- Shipping costs and delivery times
- Courier partners
- Returns and refunds
- Laptop and smartwatch warranties
- Extended warranty plans
- Product troubleshooting
- Account recovery
- Payment methods

If the required information is not supported by the available TechNova knowledge base, the chatbot is instructed to respond that it does not know based on the available knowledge.

---

## ✨ Key Features

### 1. Retrieval-Augmented Generation (RAG)

TechNova documents are converted into embeddings and stored in a **FAISS vector database**.

When a customer asks a question, FAISS performs semantic similarity search and retrieves candidate documents from the TechNova knowledge base.

---

### 2. GPT-Based Reranking

The initial documents retrieved by FAISS are passed through a second-stage GPT-based reranker.

Each candidate document receives a relevance score from **0 to 10**.

The current retrieval pipeline:

```text
Customer Question
        ↓
FAISS Retrieval
        ↓
4 Candidate Documents
        ↓
GPT Reranker
        ↓
Relevance Score (0-10)
        ↓
Remove Documents Below Threshold
        ↓
Keep Maximum 2 Relevant Documents
```

This helps reduce irrelevant context before the final answer is generated.

---

### 3. Neo4j Knowledge Graph

Structured TechNova information is also stored in a **Neo4j knowledge graph**.

The graph contains information and relationships involving:

- Products
- Shipping methods
- Courier partners
- Return policies
- Warranty policies
- Troubleshooting information
- Account support
- Payment policies

The chatbot can therefore use both:

```text
FAISS Vector Context
+
Neo4j Knowledge Graph Context
```

when generating an answer.

---

### 4. Conversation Memory

Each chatbot conversation receives a unique session ID.

Recent conversation history is maintained so the chatbot can understand follow-up questions.

For example:

```text
User:
What is the warranty for a TechNova laptop?

Assistant:
TechNova laptops include a 1-year limited warranty.

User:
Does it cover accidental damage?
```

The chatbot can understand that **"it"** refers to the laptop warranty from the previous message.

---

### 5. Follow-Up Question Contextualization

Before retrieval, follow-up questions can be converted into standalone questions.

For example:

```text
Does it cover accidental damage?
```

can be contextualized using the previous conversation into something similar to:

```text
Does the TechNova laptop warranty cover accidental damage?
```

This improves retrieval accuracy.

---

### 6. NeMo Guardrails

**NVIDIA NeMo Guardrails** is used for input and output safety checks.

The input guardrail helps detect requests involving:

- Prompt injection
- Jailbreak attempts
- Requests to reveal hidden instructions
- Requests for API keys or credentials
- Attempts to bypass the TechNova knowledge-base restriction
- Malicious instructions

The output guardrail checks the generated response before it is returned to the customer.

---

### 7. DeepEval Evaluation

The RAG application is evaluated separately using **DeepEval**.

The evaluation covers metrics such as:

- Answer Relevancy
- Faithfulness
- Contextual Relevancy

The evaluation process is kept separate from the production chatbot.

---

## 🏗️ Application Architecture

```text
Customer
   |
   v
HTTPS Domain
   |
   v
Traefik Reverse Proxy
   |
   v
Streamlit Frontend
   |
   v
FastAPI Backend
   |
   v
Input Guardrail
   |
   v
Conversation Contextualization
   |
   v
FAISS Candidate Retrieval
   |
   v
GPT Reranking
   |
   v
Relevant Documents
   |
   +-------------------+
   |                   |
   v                   v
FAISS Context      Neo4j Knowledge Graph
   |                   |
   +---------+---------+
             |
             v
         OpenAI LLM
             |
             v
       Output Guardrail
             |
             v
      Customer Response
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| FastAPI | Backend REST API |
| Streamlit | Chatbot frontend |
| LangChain | RAG and LLM integration |
| FAISS | Vector similarity search |
| OpenAI Embeddings | Document embeddings |
| OpenAI GPT | Answer generation, reranking and contextualization |
| Neo4j | Knowledge graph |
| NeMo Guardrails | Input and output safety |
| DeepEval | RAG evaluation |
| Docker | Application containerization |
| Docker Compose | Multi-container management |
| Traefik | Reverse proxy and HTTPS routing |
| Let's Encrypt | SSL certificate |
| Hostinger VPS | Production hosting |
| GitHub | Source-code management |

---

## 📂 Project Structure

```text
AI-Customer-Support-Chatbot/
│
├── backend/
│   ├── backend.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── frontend/
│   ├── frontend.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── evaluation/
│   └── evaluation files
│
├── technova_corpus/
│   └── TechNova knowledge-base documents
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## 🔎 How the RAG Pipeline Works

### Step 1 — Customer Question

The customer enters a question through the Streamlit chatbot interface.

Example:

```text
How long does international shipping take?
```

---

### Step 2 — FastAPI Backend

Streamlit sends the question and the customer's session ID to:

```text
POST /chat
```

on the FastAPI backend.

---

### Step 3 — Input Guardrail

The customer question first passes through the NeMo input guardrail.

Unsafe requests or attempts to manipulate the chatbot can be blocked before retrieval occurs.

---

### Step 4 — Conversation Contextualization

If the question is a follow-up question, recent conversation history is used to convert it into a standalone question.

This helps FAISS understand what the customer is referring to.

---

### Step 5 — FAISS Retrieval

The question is compared against the TechNova knowledge base.

FAISS retrieves candidate documents based on semantic similarity.

---

### Step 6 — GPT Reranking

The candidate documents are evaluated by the GPT reranker.

Each document receives a relevance score.

Documents below the configured threshold are removed.

Only the most relevant documents are passed to the final generation stage.

---

### Step 7 — Neo4j Retrieval

Structured information from the Neo4j knowledge graph is retrieved and added as additional context.

---

### Step 8 — Answer Generation

The LLM receives:

```text
Conversation History
+
Customer Question
+
Reranked FAISS Context
+
Neo4j Context
```

The model is instructed to answer only using the available TechNova information.

---

### Step 9 — Output Guardrail

The generated response passes through the output guardrail.

The final safe response is then returned to the customer.

---

## 💬 Example

### Customer Question

```text
How long does international shipping take?
```

### Example Response

```text
International shipping typically takes 7-14 business days.
```

The answer is generated using information available in the TechNova knowledge base.

---

## 🧠 Unknown Information Handling

The chatbot is instructed not to invent TechNova information.

For example, if a customer asks:

```text
What is the price of a TechNova laptop?
```

and pricing information is not available in the knowledge base, the chatbot should respond:

```text
I don't know based on the available TechNova knowledge base.
```

This helps reduce unsupported answers.

---

## 🐳 Docker

The application is containerized using Docker.

The main application containers are:

```text
technova-backend
technova-frontend
```

The backend runs FastAPI on:

```text
8000
```

The frontend runs Streamlit on:

```text
8501
```

Inside Docker, the Streamlit frontend communicates with FastAPI using:

```text
http://backend:8000
```

Docker Compose manages the containers and networking.

---

## 🚀 Production Deployment

The application is deployed on an **Ubuntu VPS hosted by Hostinger**.

The deployment flow is:

```text
GitHub Repository
       |
       v
Hostinger VPS
       |
       v
Docker Compose
       |
       v
Frontend + Backend Containers
       |
       v
Traefik Reverse Proxy
       |
       v
HTTPS
       |
       v
dc095.tech
```

---

## 🔒 HTTPS

Traefik is used as the reverse proxy for the production application.

Incoming requests to:

```text
https://dc095.tech
```

are routed by Traefik to the Streamlit frontend container.

HTTPS is enabled using a **Let's Encrypt SSL certificate**.

HTTP requests are automatically redirected to HTTPS.

---

## 🔐 Environment Variables

Sensitive credentials are stored using environment variables.

Example `.env` structure:

```env
OPENAI_API_KEY=your_openai_api_key

NEO4J_URI=your_neo4j_uri
NEO4J_USERNAME=your_neo4j_username
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=your_database_name
```

The real `.env` file is excluded from Git using `.gitignore`.

**API keys, passwords and other credentials should never be committed to GitHub.**

---

## 💻 Local Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
```

Move into the project:

```bash
cd AI-Customer-Support-Chatbot
```

---

### 2. Create the Environment File

Create:

```text
.env
```

and add the required OpenAI and Neo4j credentials.

---

### 3. Start the Application with Docker

Run:

```bash
docker compose up --build
```

The frontend will be available locally at:

```text
http://localhost:8501
```

The backend will be available locally at:

```text
http://localhost:8000
```

---

## 🔌 API Endpoints

### Health Check

```text
GET /health
```

Used to verify that the FastAPI backend is running.

---

### Chat

```text
POST /chat
```

Receives the session ID and customer question and returns the chatbot response.

Example request:

```json
{
    "session_id": "example-session",
    "question": "How long does international shipping take?"
}
```

---

### Clear Conversation Memory

```text
POST /clear-memory
```

Clears the stored conversation history for the specified session.

---

## 🧪 RAG Evaluation

DeepEval is used during development to evaluate the quality of the RAG pipeline.

The evaluation helps measure whether:

- The generated answer is relevant to the customer's question.
- The generated answer is faithful to the retrieved information.
- The retrieved context is relevant to the customer's question.

DeepEval is not required when serving normal customer requests in production.

---

## 🎯 What This Project Demonstrates

This project provides practical experience with:

- Generative AI
- Retrieval-Augmented Generation
- Semantic search
- Vector databases
- LLM-based reranking
- Knowledge graphs
- Prompt engineering
- Conversation memory
- AI guardrails
- RAG evaluation
- REST APIs
- Frontend/backend integration
- Docker
- Docker Compose
- Linux VPS deployment
- Reverse proxies
- Domain configuration
- HTTPS/SSL
- Git and GitHub

---

## 🔮 Future Improvements

Possible future improvements include:

- Persistent conversation memory using Redis or a database
- Larger real-world knowledge bases
- Improved hybrid retrieval
- Dedicated reranking models
- User authentication
- Human-agent escalation
- Support-ticket creation
- Customer feedback collection
- Monitoring and logging
- Automated CI/CD deployment from GitHub

---

## 📄 Disclaimer

**TechNova is a fictional company created for this project.**

All policies, products, shipping information, warranties, troubleshooting instructions and other knowledge-base content are sample data created for educational and demonstration purposes.