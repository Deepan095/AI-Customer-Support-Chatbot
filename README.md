## Live Demo

The TechNova Customer Support Chatbot is deployed on a Hostinger VPS using Docker and Traefik.

Live application:

https://dc095.tech

### Deployment

The production deployment uses:

- Docker and Docker Compose
- Hostinger VPS
- Traefik reverse proxy
- HTTPS with Let's Encrypt SSL
- GitHub for source code management

### Deployment Architecture

User
↓
HTTPS Domain
↓
Traefik
↓
Streamlit Frontend
↓
FastAPI Backend
↓
FAISS + GPT Reranking + Neo4j
↓
OpenAI LLM