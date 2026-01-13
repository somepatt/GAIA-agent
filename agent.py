from __future__ import annotations

import os
from typing import TypedDict, Annotated

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from langchain_openai import ChatOpenAI

from tools import get_tools


# LangChain v1: state schema must be TypedDict (Pydantic models are not supported as state_schema).
class AgentState(TypedDict, total=False):
    # messages is handled internally by create_agent runtime,
    # but you can extend state if you need tool-accessible fields later.
    user_preferences: dict
    messages: Annotated[list[AnyMessage], add_messages]


SYSTEM_PROMPT = """
You are a strong general-purpose assistant.
Principles:
- Be accurate.
- Prefer using tools when it improves correctness (web search for fresh info, file readers for provided documents).
- When given files/images/audio: use the appropriate tool to extract content before answering.
- If asked to summarize: produce a structured summary with key points and takeaways.
- If uncertain: use web_search_tavily or fetch_url_text rather than guessing.
- Avoid hallucinations; be explicit about assumptions.
Tooling:
- web_search_tavily: web search for up-to-date facts
- read_file: extract text from local files (.txt/.py/.pdf/.xlsx, etc.)
- image_to_text: understand images and extract text
- audio_to_text: transcribe audio/video (requires OPENAI_API_KEY for best results)
- youtube_summarize: summarize YouTube videos via transcript
- arxiv_summarize: summarize arXiv papers via metadata+PDF text
Your answer should only start with "FINAL ANSWER: ", then follows with the answer. Without explanations.
"""


def _openrouter_api_key() -> str:
    # чтобы не путать с OPENAI_API_KEY
    v = os.getenv("OPENROUTER_API_KEY")
    if not v:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return v

def _model_name() -> str:
    return os.getenv("AGENT_MODEL", "google/gemma-3-27b-it:free")


# Create the agent graph immediately so you can import it and run.
# create_agent returns a compiled LangGraph graph. (LangChain docs)
tools = get_tools()
checkpointer = InMemorySaver()
# model = init_chat_model(_model_name())

model = ChatOpenAI(
    model=_model_name(),
    api_key=_openrouter_api_key(),
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": os.getenv("APP_URL", "http://localhost"),
        "X-Title": os.getenv("APP_NAME", "LangGraph Agent"),
    },
    temperature=0.0,
)
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    state_schema=AgentState,
    checkpointer=checkpointer,
)
