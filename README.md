# 🧠 AI Talent Matching System (RAG + Multi-Agent AI)

An AI-powered recruitment system that uses Retrieval-Augmented Generation (RAG) and multi-agent architecture to analyze resumes, evaluate candidate skills, and recommend the most suitable candidates based on job requirements.

---

## 🚀 Features

- Resume ingestion from Excel dataset
- Semantic text chunking for RAG pipeline
- Vector search using Qdrant
- Multi-agent AI system:
  - Resume search agent
  - Skill analysis agent
  - Candidate recommendation agent
  - Supervisor routing agent
- Skill gap analysis between job requirements and candidates
- Candidate comparison using LLM reasoning
- Ranked candidate recommendations
- Streamlit chat interface
- Token usage tracking & cost estimation
- Langfuse observability

---

## 🏗️ System Architecture

User Query → Streamlit UI → Supervisor Agent → Tool Routing → Qdrant Vector DB → Embeddings (OpenAI) → Retrieval → LLM → Response

---

## 🧠 Core Components

### RAG Pipeline
- Load resume dataset
- Clean and preprocess text
- Split into semantic chunks
- Generate embeddings
- Store in Qdrant

### Vector Database
- Stores resume embeddings
- Enables semantic search
- Supports metadata filtering

### Multi-Agent System
- Supervisor Agent (routing)
- Search Agent
- Skill Analysis Agent
- Recommendation Agent

### AI Tools
- Resume search
- Skill gap analysis
- Candidate comparison
- Candidate ranking

### Streamlit UI
- Chat interface
- Conversation history
- Tool output display
- Token usage tracking

---

## 🛠️ Tech Stack

Python, Streamlit, LangChain, OpenAI API, Qdrant, Langfuse, Pandas, Scikit-learn

---

## 📁 Project Structure

rag-recruitment-assistant/

- agent_st/
  - recruitment_agents.py
  - app.py
- data/
  - Resume.xlsx
  - data_ingestion.py
- assets/
  - Banner.png
- requirements.txt
- README.md

---

## ⚙️ How to Run

### 1. Clone repository
git clone https://github.com/AndreSetiawan-85/03-rag-recruitment-assistant.git  
cd 03-rag-recruitment-assistant  

### 2. Install dependencies
pip install -r requirements.txt  

### 3. Create environment variables
Create .env file and add:

OPENAI_API_KEY=your_key  
QDRANT_URL=your_url  
QDRANT_API_KEY=your_key  
QDRANT_COLLECTION_NAME=your_collection  
EMBEDDINGS_MODEL=text-embedding-3-small  

### 4. Run data ingestion
python rag/ingestion.py  

### 5. Run Streamlit app
streamlit run app.py  

---

## 📊 Key Capabilities

- Semantic resume search
- AI candidate ranking
- Skill gap analysis
- Multi-agent reasoning
- Interactive AI chatbot

---

## 📌 Example Use Cases

- Find candidates with Python & ML skills
- Compare two candidates
- Analyze skill gaps
- Recommend best candidates for a role

---

## 🚀 Future Improvements

- PDF resume upload
- Hybrid search (BM25 + vector search)
- Authentication system
- Cloud deployment
- Role-based access control

---

## 👨‍💻 Author

https://github.com/AndreSetiawan-85
