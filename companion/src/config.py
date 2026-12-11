"""
Application configuration and environment management.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


APP_NAME = "Conversational Steering Companion"

LLM_PROVIDER = "Groq"
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_API_KEY = os.getenv("GROQ_API_KEY", "")

LLM_TIMEOUT = 60.0
# Maximum generated tokens per conversational LLM response.
# Increased to accommodate longer explanations, code, and tables.
# POC completion budget to support extended conversations
# within the Groq free-tier token allowance.
MAX_COMPLETION_TOKENS = 1024

# Maximum preceding exchanges transmitted to the hosted LLM.
MAX_CONTEXT_EXCHANGES = 3

# Conservative input-content budget, including the system prompt.
MAX_CONTEXT_BYTES = 6000

MODEL_REASONING_EFFORT = {
    "openai/gpt-oss-120b": "low",
    "openai/gpt-oss-20b": "low",
    "qwen/qwen3.8-27b": "none",
}

MODEL_NAMES = {
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "openai/gpt-oss-20b": "GPT-OSS-20B",
    "qwen/qwen3.8-27b": "Qwen3.8-27B",
}

MODEL_DISPLAY_NAME = MODEL_NAMES.get(LLM_MODEL, LLM_MODEL)

SYSTEM_PROMPT = (
    f"You are a general-purpose conversational AI assistant "
    f"powered by {MODEL_DISPLAY_NAME}. "
    "Help users accomplish their tasks accurately and effectively. "
    "Follow their instructions and acknowledge uncertainty "
    "when appropriate."
)

# ============================================================
# CONVERSATIONAL RESPONSE LENGTH GUIDANCE
# ============================================================

# Apply the same response-length guidance in Advisory and
# Augmented modes. Preserve the existing provider token limit.

SYSTEM_PROMPT += (
    "\n\nAnswer directly and concisely. Match the depth of your "
    "response to the user's request. Avoid unnecessary headings, "
    "tables, repetitive summaries and excessive background. "
    "Prioritize essential information and aim to complete your "
    "answer comfortably within the available response budget. "
    "Provide greater detail when requested or necessary."
)