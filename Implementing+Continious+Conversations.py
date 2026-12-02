import os
import sqlite3
import uuid
from datetime import datetime
from dotenv import load_dotenv
import gradio as gr
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


def get_date():
    """Get the current date"""
    print("I was called")
    return datetime.now().strftime("%Y-%m-%d")


conn = sqlite3.connect("chatbot_memory.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)

llm = ChatOllama(model="qwen2.5:3b")

system_prompt = """
You are a helpful assistant.
Answer all user's queries.
Use the get_date tool if the user is asking about the today's date.
"""

agent = create_agent(model=llm, tools=[get_date], system_prompt=system_prompt, checkpoint=checkpoint)


def chat(message, history, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config
    )
    last_response = response["messages"][-1].content
    return last_response


with gr.Blocks() as demo:
    gr.Markdown("# AI Chatbot")
    thread_id_state = gr.State(value=lambda: str(uuid.uuid4()))
    gr.ChatInterface(fn=chat, additional_inputs=[thread_id_state])

demo.launch()