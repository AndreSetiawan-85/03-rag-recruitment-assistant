from langchain_core.tools import tool
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI
from qdrant_client import QdrantClient
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel, Field
from typing import List, Optional
import streamlit as st
from langchain.agents import create_agent

lf = Langfuse()
langfuse_handler = CallbackHandler()

qdrant_client = QdrantClient(
    url = st.secrets["QDRANT_URL"],
    api_key = st.secrets["QDRANT_API_KEY"]
)

embeddings = OpenAIEmbeddings(
    model = st.secrets["EMBEDDINGS_MODEL"],
    api_key = st.secrets["OPENAI_API_KEY"]
)

vector_store = QdrantVectorStore(
        client = qdrant_client,
        collection_name = st.secrets["QDRANT_COLLECTION_NAME"],
        embedding = embeddings  
    )  

model = ChatOpenAI(
    model = st.secrets["LLM_MODEL"],
    api_key = st.secrets["OPENAI_API_KEY"]
)

class AgentInput(BaseModel):
    """ Input for search resume """
    query: str = Field(description = "Search query from user")
    history: str = Field(description = "Summary of chat history from user")

@tool
def search_resume(query: str, k: int = 5) -> str:
    """ Retrieve relevant resumes from vector store based on user query """

    docs = vector_store.similarity_search_with_score(query, k=k)

    if not docs:
        return "No relevant document found."

    formatted_results = []
    for idx, result in enumerate(docs):
        formatted_results.append(f"""Resume {idx + 1}:
- ID: {result[0].metadata.get('row_index', 'N/A')}
- Category: {result[0].metadata.get('category', 'N/A')}
- Relevant Score: {result[1]:.3f}
- Content Preview: {result[0].page_content[:300]}""")
    return "\n".join(formatted_results)

def get_resume_by_id(candidate_id: str) -> str:
    results = vector_store.similarity_search_with_score(f"id:{candidate_id}", k=1)
    if results:
        return results[0][0].page_content
    return "Resume not found."

def get_resume_by_name(candidate_name: str) -> str:
    results = vector_store.similarity_search_with_score(f"name:{candidate_name}", k=1)
    if results:
        return results[0][0].page_content
    return "Resume not found."

class SkillSearchInput(BaseModel):
    skills: List[str] = Field(description = "List of required skills to search for")
    category: Optional[str] = Field(default = None, description="Optional category filter (e.g., IT, HR)")
    k: int = Field(default = 5, description = "Number of results to return")

@tool(args_schema = SkillSearchInput)
def search_resume_skill(skills: List[str], category: Optional[str] = None, k: int = 5) -> str:
    """
    Search resumes based on required skills and optional category.

    Use this tool when:
    - User asks for candidates with specific skills
    - User wants skill-based filtering or comparison

    Args:
        skills: List of required skills to search for
        category: Optional category filter (e.g., IT, HR)
        k: Number of results to return

    Returns:
        Formatted string with search results
    """

    if not skills:
        return "Error: No Skill Provided"

    skill_query = " ".join(skills)
    docs_with_scores = vector_store.similarity_search_with_score(skill_query, k = k)
    if not docs_with_scores:
        return "No matching candidates found."
    
    results = []
    for idx, (doc, score) in enumerate(docs_with_scores):
        if category:
            doc_category = doc.metadata.get('category', '').lower()
            if category.lower() not in doc_category:
                continue
        results.append(f"""
Candidate {idx + 1}:
- ID: {doc.metadata.get('row_index', 'N/A')}
- Category: {doc.metadata.get('category', 'N/A')}
- Match Score: {score:.3f}
- Preview: {doc.page_content[:250]}...
""")
    
    if not results:
        return f"No candidates found with skills: {', '.join(skills)}" + (f" in category: {category}" if category else "")
    
    header = f"Found {len(results)} candidates with skills: {', '.join(skills)}"
    if category:
        header += f" in category: {category}"
    return header + "\n" + "\n".join(results)

@tool
def compare_skills(candidate_a: str, candidate_b: str, input_type: str = "id") -> str:
    """
    Compare skills between two candidates. Input can be:
    - 'id' : candidate IDs from the database/vector store
    - 'name' : candidate names
    - 'text' : full resume text

    Returns shared skills and unique skills for each candidate.
    """
    
    def get_resume(candidate, input_type):
        if input_type == "id":
            return get_resume_by_id(candidate)
        elif input_type == "name":
            return get_resume_by_name(candidate)
        elif input_type == "text":
            return candidate
        else:
            raise ValueError("input_type must be 'id', 'name', or 'text'")
    
    resume_a = get_resume(candidate_a, input_type)
    resume_b = get_resume(candidate_b, input_type)
    
    prompt = f"""
Extract the skills from the following resumes and compare them:
Candidate A: {resume_a}
Candidate B: {resume_b}

Show:
1. Shared skills
2. Unique skills of Candidate A
3. Unique skills of Candidate B
"""
    response = model.invoke(
    [{"role": "user", "content": prompt}],
    config={"callbacks": [langfuse_handler]}
)
    return response.content

class SkillGapInput(BaseModel):
    candidate_id: str = Field(description="ID of the candidate to analyze")
    required_skills: List[str] = Field(description = "List of skills required for the position")

class CandidateRecommendationInput(BaseModel):
    required_skills: List[str] = Field(description = "List of skills required for the position")
    top_k: Optional[int] = Field(default = 5, description = "Number of top candidates to recommend")

@tool(args_schema=SkillGapInput)
def skill_gap_analysis(candidate_id: str, required_skills: List[str]) -> str:
    """
    Analyze the skill gap of a candidate compared to required skills.
    
    Args:
        candidate_id: ID of the candidate to analyze
        required_skills: List of skills required for the position
    
    Returns:
        Analysis result with matched skills, missing skills, and match percentage
    """
    resume_text = get_resume_by_id(candidate_id)
    
    if resume_text == "Resume not found.":
        return f"Error: Candidate {candidate_id} not found"
    
    prompt = f"""
Candidate Resume: {resume_text}

Required Skills: {', '.join(required_skills)}

Instructions: 
1. Identify which required skills the candidate possesses.
2. Identify the missing skills (skill gap).
3. Calculate the match percentage.

Provide a clear analysis in the following format:
- Matched Skills: [list skills the candidate has]
- Missing Skills: [list skills the candidate lacks]
- Match Percentage: [calculate percentage]
- Recommendation: [brief assessment]
"""
    response = model.invoke(
    [{"role": "user", "content": prompt}],
    config={"callbacks": [langfuse_handler]}
)
    return f"Skill Gap Analysis for Candidate {candidate_id}:\n\n{response.content}"

@tool(args_schema=CandidateRecommendationInput)
def candidate_recommendation(required_skills: List[str], top_k: int = 5) -> str:
    """
    Recommend the best candidates based on required skills.
    
    Args:
        required_skills: List of skills required for the position
        top_k: Number of top candidates to recommend
    
    Returns:
        Recommended candidates ranked by relevance
    """
    skill_query = " ".join(required_skills)
    docs_with_scores = vector_store.similarity_search_with_score(skill_query, k=top_k)

    if not docs_with_scores:
        return "No candidates found matching the required skills."

    results = []
    for idx, (doc, score) in enumerate(docs_with_scores):
        results.append(f"""
Rank {idx + 1}:
- Candidate ID: {doc.metadata.get("row_index", f"N/A-{idx}")}
- Category: {doc.metadata.get("category", "N/A")}
- Match Score: {score:.3f}
- Resume Preview: {doc.page_content[:250]}...
""")
    
    header = f"Top {len(results)} Candidates for Skills: {', '.join(required_skills)}\n"
    return header + "\n".join(results)

search_resume_prompt = """You are a helpful assistant that searches resumes based on user queries.
Use the search_resume tool to find relevant candidates.
Provide clear and structured responses."""

search_resume_agent = create_agent(
    model=model, 
    tools=[search_resume], 
    system_prompt=search_resume_prompt
)

search_resume_skill_prompt = """You are a skills analysis assistant.
Use the available tools to search resumes by skills, compare skills, and perform skill gap analysis.
Provide detailed insights about candidate skills."""

search_resume_skill_agent = create_agent(
    model=model, 
    tools=[search_resume_skill, compare_skills, skill_gap_analysis], 
    system_prompt=search_resume_skill_prompt
)

candidate_recommendation_prompt = """You are a candidate recommendation assistant.
Use the candidate_recommendation tool to suggest the best candidates based on required skills.
Rank candidates by relevance and explain your recommendations."""

candidate_recommendation_agent = create_agent(
    model=model, 
    tools=[candidate_recommendation], 
    system_prompt=candidate_recommendation_prompt
)

supervisor_prompt = """You are a supervisor agent that coordinates other specialized agents.
You have access to all tools for resume search, skill analysis, and candidate recommendation.
Route queries to appropriate tools and synthesize results effectively.
Always provide comprehensive and helpful responses."""

supervisor_agent = create_agent(
    model=model,
    tools=[search_resume, search_resume_skill, compare_skills, skill_gap_analysis, candidate_recommendation],
    system_prompt=supervisor_prompt
)

Supervisor = supervisor_agent