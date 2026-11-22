import json
import re
import time
import sqlite3
from pathlib import Path
from importlib import import_module
import numpy as np
import ollama
import redis

BASE_DIR = Path(__file__).resolve().parent.parent
CHAT_DB_PATH = BASE_DIR / "data" / "chat_history.db"

prompt_mod = import_module("01_prompt_and_memory")
mcp_mod = import_module("03_mcp_server")
rag_mod = import_module("02_rag_ingestion")
auth_mod = import_module("04_auth_rbac")

REDIS_HOST = "127.0.0.1"
REDIS_PORT = 6379
CACHE_KEY_PREFIX = "aegis_semantic_cache:"
SIMILARITY_THRESHOLD = 0.86  

EMBED_MODEL = "nomic-embed-text"
SMALL_FAST_MODEL = prompt_mod.CHAT_MODEL
FRONTIER_LOCAL_MODEL = prompt_mod.CHAT_MODEL

redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def retrieve_cross_chat_memory(query: str, current_session_id: str, user_role: str) -> str:
    try:
        query_vec = ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
        role_cache_key = f"{CACHE_KEY_PREFIX}{user_role}"
        cached_entries = redis_client.lrange(role_cache_key, 0, -1)
        
        relevant_memories = []
        for item_json in cached_entries:
            item = json.loads(item_json)
            if item["query"] == query: continue
                
            score = cosine_similarity(query_vec, item["vector"])
            if score > 0.65: 
                relevant_memories.append(f"User previously asked: '{item['query']}'\nAssistant answered: '{item['response'][:300]}...'")
        
        if relevant_memories:
            return "\n\n".join(relevant_memories[:3])
    except Exception as e:
        print(f"[*] Memory retrieval error: {e}")
    return ""

def check_semantic_cache(query: str, user_role: str) -> tuple[str | None, list[float], float]:
    query_vec = ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
    role_cache_key = f"{CACHE_KEY_PREFIX}{user_role}"
    cached_entries = redis_client.lrange(role_cache_key, 0, -1)
    best_match, best_score = None, 0.0

    for item_json in cached_entries:
        item = json.loads(item_json)
        score = cosine_similarity(query_vec, item["vector"])
        if score > best_score:
            best_score = score
            best_match = item

    if best_match and best_score >= SIMILARITY_THRESHOLD:
        return best_match["response"], query_vec, best_score
    return None, query_vec, best_score

def store_in_semantic_cache(query: str, query_vec: list[float], response: str, user_role: str):
    res_lower = response.lower()
    if "http://" in res_lower or "https://" in res_lower:
        return  
    if any(x in res_lower for x in ["do not see that in your indexed files", "retrieved_local_context", "no relevant local files",
                                    "don't have that information", "do not have that information", "isn't in them", "not in the excerpts"]):
        return
    role_cache_key = f"{CACHE_KEY_PREFIX}{user_role}"
    entry = {"query": query, "vector": query_vec, "response": response, "timestamp": time.time()}
    redis_client.rpush(role_cache_key, json.dumps(entry))

def invalidate_semantic_cache():
    """Drop cached answers (call after the knowledge base changes so stale answers aren't served)."""
    try:
        for key in redis_client.scan_iter(f"{CACHE_KEY_PREFIX}*"):
            redis_client.delete(key)
    except Exception as e:
        print(f"[*] Cache invalidation error: {e}")

AGENT_KEYWORDS = [
    "file", "contract", "pin", "workout", "split", "diet", "meal",
    "task", "to-do", "todo", "add", "list", "save", "note", "markdown",
    "start date", "position", "vault", "indexed", "schedule",
    "search", "web", "internet", "look up", "lookup", "online", "fetch", "rate", "rupee", "euro",
    "run", "command", "terminal", "execute", "ls", "dir", "check", "folder",
    "skill", "learn", "teach", "routine", "remember how to"
]

ROUTE_FAST = "fast"
ROUTE_AGENT = "agent"
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|yo|thanks|thank you|ok|okay|cool|nice|good (morning|afternoon|evening|night)|bye)\b[\s!.?,]*$", re.I)

def classify_and_route(query: str) -> str:
    """Only pure small talk skips the tool-using agent. Everything else (files, web, tasks, facts)
    goes to the agent, which decides which tool to call. (Model names are identical, so route by label.)"""
    return ROUTE_FAST if SMALL_TALK.match(query) else ROUTE_AGENT

def model_for_route(route: str) -> str:
    return SMALL_FAST_MODEL if route == ROUTE_FAST else FRONTIER_LOCAL_MODEL

def stream_fast_model(user_query: str, sys_prompt: str, chat_history: list = None):
    messages = [{"role": "system", "content": sys_prompt}]
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": user_query})
    
    stream_res = ollama.chat(
        model=SMALL_FAST_MODEL,
        messages=messages,
        stream=True,
        options=prompt_mod.LLM_OPTIONS
    )
    for chunk in stream_res:
        yield chunk['message']['content']

def routed_query(user_query: str, session_jwt: str, chat_history: list = None, current_session_id: str = None, active_skill: str = None) -> dict:
    start_time = time.perf_counter()
    session = auth_mod.verify_token_and_permissions(session_jwt)
    user_role = session["role"]

    q_words = set(user_query.lower().split())
    is_followup = bool(chat_history) and bool(q_words & {"this", "that", "it", "more", "instead", "change", "no", "also", "yes", "approved", "run"})

    cached_ans, query_vec, sim_score = (None, None, 0.0)
    if not is_followup:
        cached_ans, query_vec, sim_score = check_semantic_cache(user_query, user_role)

    if cached_ans:
        elapsed = time.perf_counter() - start_time
        return {"source": f"REDIS_SEMANTIC_CACHE", "model_used": "NONE", "latency_sec": round(elapsed, 3), "response": cached_ans}

    memory_context = retrieve_cross_chat_memory(user_query, current_session_id, user_role)
    route = classify_and_route(user_query) if not is_followup else ROUTE_AGENT
    target_model = model_for_route(route)
    doc_context = rag_mod.retrieve_context(mcp_mod.build_rag_query(user_query, chat_history), allowed_clearances=session["allowed_clearances"])
    used_docs = "No relevant local files" not in doc_context

    if route == ROUTE_FAST:
        sys_prompt = prompt_mod.load_system_prompt(retrieved_context=doc_context, memory_context=memory_context, active_skill=active_skill)
        messages = [{"role": "system", "content": sys_prompt}, *(chat_history or []), {"role": "user", "content": user_query}]
        res = ollama.chat(model=SMALL_FAST_MODEL, messages=messages, options=prompt_mod.LLM_OPTIONS)
        answer = res["message"]["content"]
    else:
        answer = mcp_mod.run_agent_turn(user_query, session_jwt=session_jwt, chat_history=chat_history, memory_context=memory_context, active_skill=active_skill, retrieved_context=doc_context)

    if not is_followup and query_vec is not None and not used_docs:
        store_in_semantic_cache(user_query, query_vec, answer, user_role)

    elapsed = time.perf_counter() - start_time
    return {"source": "LIVE_INFERENCE", "model_used": target_model, "latency_sec": round(elapsed, 3), "response": answer}