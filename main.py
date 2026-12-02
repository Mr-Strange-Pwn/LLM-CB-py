import os
import sqlite3
import uuid
from datetime import datetime

import gradio as gr
from dotenv import load_dotenv

# LangChain / LangGraph Imports
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

# --- Tool Definitions ---

@tool
def get_date(query: str = ""):
    """Get the current date. Use this when the user asks about today's date."""
    print("Tool 'get_date' was called")
    return datetime.now().strftime("%Y-%m-%d")

search_tool = TavilySearch(max_results=3)
tools = [get_date, search_tool]

# --- Database Setup ---

conn = sqlite3.connect("chatbot_memory.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)

# --- Model Setup ---

llm = ChatOllama(model="qwen3.5:4b")

system_prompt = """
You are a helpful assistant.
Answer all user's queries.
ONLY use the get_date tool if the user is explicitly asking about today's date.
Use the search tool for answering questions that require up-to-date information.
"""

# --- Agent Construction ---

# Pass checkpointer and prompt directly; create_react_agent returns a compiled graph
graph = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt,
    checkpointer=checkpoint,
)

# --- Gradio Logic ---

def chat(message, history, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    response = graph.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config,
    )
    return response["messages"][-1].content

with gr.Blocks() as demo:
    gr.Markdown("# AI Chatbot")
    thread_id = gr.State(value=lambda: str(uuid.uuid4()))
    gr.ChatInterface(fn=chat, additional_inputs=[thread_id])

demo.launch()