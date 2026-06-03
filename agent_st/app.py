import streamlit as st
from langchain_core.messages import ToolMessage
from agent_st.recruitment_agents import Supervisor as agent
from langfuse.langchain import CallbackHandler

st.set_page_config(
    page_title = "RAG Resume Chatbot", layout = "wide")

langfuse_handler = CallbackHandler()

def send_chat(question: str, history: list) -> dict:
    """Process a chat conversation with AI agent

    Args:
        question (str): User's latest question
        history (list): List of previous messages in conversation, each as a dict with "role" ("user" or "assistant") and "content" (text).
    
    Returns:
        dict: Contains AI's answer, total input/output tokens, and estimated cost"""

    result = agent.invoke(
        {"messages": history + [{"role": "user", "content": question}]},
        config = {"callbacks": [langfuse_handler]}
    )
    answer = result["messages"][-1].content

    total_input_tokens = 0
    total_output_tokens = 0

    for message in result["messages"]:
        if "usage_metadata" in message.response_metadata:
            total_input_tokens += message.response_metadata["usage_metadata"]["input_tokens"]
            total_output_tokens += message.response_metadata["usage_metadata"]["output_tokens"]
        elif "token_usage" in message.response_metadata:
            total_input_tokens += message.response_metadata["token_usage"].get("prompt_tokens", 0)
            total_output_tokens += message.response_metadata["token_usage"].get("completion_tokens", 0)

    price = 17_000*(total_input_tokens*0.15 + total_output_tokens*0.6)/1_000_000

    tool_messages = []
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            tool_message_content = message.content
            tool_messages.append(tool_message_content)

    response = {
        "answer": answer,
        "price": price,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "tool_messages": tool_messages
    }
    return response

with st.sidebar:
    st.markdown("### Andre Setiawan")
    st.caption("Capstone Project Module 03")
    st.divider()

    st.markdown("**Application Function**")
    st.markdown("- Ask About Applicant Resume")
    st.markdown("- Skills & Experiences Analyze")
    st.markdown("- Job Matching Based on RAG")
    st.divider()
    st.caption("Built with Streamlit & LLM")

st.image("assets/Banner.png", width = "stretch")
st.title("Chatbot Resumes Job Applicant")

if "messages" not in st.session_state: 
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask Me All About Resumes"):
    messages_history = st.session_state.get("messages", [])[-20:]
    history = "\n".join([f'{msg["role"]}: {msg["content"]}' for msg in messages_history]) or " "

    with st.chat_message("user"):
        st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        response = send_chat(prompt, messages_history)
        answer = response["answer"]
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.expander("**Tool Calls:**"):
        st.code(response["tool_messages"])

    with st.expander("**History Chat:**"):
        st.code(history)

    with st.expander("**Usage Details:**"):
        st.code(f"input token : {response['total_input_tokens']}\noutput token : {response['total_output_tokens']}")
