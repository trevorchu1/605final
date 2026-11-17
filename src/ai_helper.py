import json
import os
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "ai_log.json"

load_dotenv(ROOT / ".env")

SYSTEM_PROMPT = (
    "You are a data science assistant helping a student analyze the Kaggle "
    "'Airline Passenger Satisfaction' dataset (about 130k survey responses; "
    "binary target: 'satisfied' vs 'neutral or dissatisfied'; service ratings "
    "on a 0-5 scale where 0 means 'not applicable'). Give specific, "
    "justified recommendations. When suggesting a method, explain its "
    "assumptions and any risks. Keep answers concise. If code is useful, "
    "use Python with pandas, scipy, or scikit-learn."
)

DECISIONS = ["accepted", "modified", "rejected"]


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=temperature)


# log storage and retrieval
def load_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    try:
        return json.loads(LOG_PATH.read_text(encoding="utf-8") or "[]")
    except json.JSONDecodeError:
        return []


def _save_log(entries: list[dict]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")



# prompt llm, log it, return the log entry
# section: which part of the analysis this is for
# context: optional extra info sent with the prompt
def ask(prompt: str, section: str, context: str | None = None) -> dict:

    user_content = prompt if not context else f"{prompt}\n\nContext:\n{context}"
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
    response = get_llm().invoke(messages)

    entry = {
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "section": section,
        "prompt": prompt,
        "context": context,
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "response": response.content,
        "decision": None,
        "justification": None,
    }
    entries = load_log()
    entries.append(entry)
    _save_log(entries)
    return entry


# accept / modify / reject a log entry with justification
def record_decision(entry_id: str, decision: str, justification: str) -> None:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    entries = load_log()
    for e in entries:
        if e["id"] == entry_id:
            e["decision"] = decision
            e["justification"] = justification
            break
    else:
        raise KeyError(f"No log entry with id {entry_id}")
    _save_log(entries)
