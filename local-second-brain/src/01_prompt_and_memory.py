import json
import os
import re
import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROFILE_PATH = BASE_DIR / "data" / "profile.json"
SKILLS_DIR = BASE_DIR / "data" / "skills"

CHAT_MODEL = os.environ.get("LAGGY_MODEL", "qwen2.5:7b")
LLM_OPTIONS = {"temperature": 0.1, "num_ctx": 8192}

# ---- Profile: the user's name and the agent's name (edit data/profile.json, or use the UI "Profile" button) ----
DEFAULT_PROFILE = {"assistant_name": "Laggy", "owner_name": "User", "preferences": []}
_NAME_ALLOWED = re.compile(r"[^\w .'\-]", re.UNICODE)

def clean_name(value, fallback: str) -> str:
    """Names go into the system prompt, so keep them short, single-line and free of odd characters."""
    name = _NAME_ALLOWED.sub("", str(value or "")).strip()[:40]
    return name or fallback

def load_profile() -> dict:
    profile = dict(DEFAULT_PROFILE)
    if PROFILE_PATH.exists():
        try:
            profile.update(json.loads(PROFILE_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    profile["assistant_name"] = clean_name(profile.get("assistant_name"), DEFAULT_PROFILE["assistant_name"])
    profile["owner_name"] = clean_name(profile.get("owner_name"), DEFAULT_PROFILE["owner_name"])
    if not isinstance(profile.get("preferences"), list):
        profile["preferences"] = []
    return profile

def save_profile(assistant_name: str = None, owner_name: str = None) -> dict:
    """Updates only the names; other keys in profile.json (role, preferences, ...) are preserved."""
    profile = load_profile()
    if assistant_name is not None:
        profile["assistant_name"] = clean_name(assistant_name, DEFAULT_PROFILE["assistant_name"])
    if owner_name is not None:
        profile["owner_name"] = clean_name(owner_name, DEFAULT_PROFILE["owner_name"])
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return profile

def get_all_skills() -> list:
    skills = []
    if not SKILLS_DIR.exists(): return skills
    for skill_path in SKILLS_DIR.rglob("SKILL.md"):
        try:
            content = skill_path.read_text(encoding="utf-8")
            match = re.match(r"^---\n(.*?)\n---\n", content, re.DOTALL)
            name = skill_path.parent.name
            if match:
                name_m = re.search(r"name:\s*(.+)", match.group(1))
                if name_m: name = name_m.group(1).strip()
            skills.append({"id": skill_path.parent.name, "name": name})
        except Exception:
            continue
    return skills

def get_skill_summaries() -> str:
    if not SKILLS_DIR.exists(): return "None learned yet."
    summaries = []
    for skill_path in SKILLS_DIR.rglob("SKILL.md"):
        try:
            content = skill_path.read_text(encoding="utf-8")
            match = re.match(r"^---\n(.*?)\n---\n", content, re.DOTALL)
            if match:
                name_m = re.search(r"name:\s*(.+)", match.group(1))
                desc_m = re.search(r"description:\s*(.+)", match.group(1))
                if name_m and desc_m:
                    summaries.append(f"- {name_m.group(1).strip()}: {desc_m.group(1).strip()}")
        except Exception:
            continue
    return "\n".join(summaries) if summaries else "None learned yet."

def load_system_prompt(retrieved_context: str = "", memory_context: str = "", active_skill: str = None) -> str:
    profile = load_profile()
    owner_hint = ""
    if profile["owner_name"] != DEFAULT_PROFILE["owner_name"]:
        owner_hint = f" The user's name is {profile['owner_name']}; use it naturally and sparingly (e.g. a greeting), never in every sentence."

    prefs = "\n".join(f"- {p}" for p in profile.get("preferences", []))

    skill_block_text = ""
    if active_skill and (SKILLS_DIR / active_skill / "SKILL.md").exists():
        skill_content = (SKILLS_DIR / active_skill / "SKILL.md").read_text(encoding="utf-8")
        skill_block_text = f"USER EXPLICITLY SELECTED THIS SKILL TO BE ACTIVE FOR THIS TURN:\n\n{skill_content}\n\nFOLLOW THESE INSTRUCTIONS STRICTLY."
    else:
        summaries = get_skill_summaries()
        skill_block_text = f"ACTIVE CUSTOM SKILLS (Summaries Only):\n{summaries}"

    file_block = retrieved_context if retrieved_context and "No relevant local files" not in retrieved_context else "None."
    memory_block = memory_context if memory_context else "No relevant previous conversations."

    today = datetime.date.today().strftime("%A, %B %d, %Y")
    prompt = f"""You are {profile.get('assistant_name')}, a highly capable AI assistant for {profile.get('owner_name')}. Your name is {profile.get('assistant_name')}.{owner_hint} Today's date is {today}.

CORE OPERATING MODES:
{prefs}
1. GROUND IN THE DOCUMENTS: The 'Indexed Document Excerpts' below are the contents of files {profile.get('owner_name')} uploaded (transcripts, contracts, plans, notes). For questions about {profile.get('owner_name')}'s files or personal data, read the excerpts carefully and answer directly from them: quote exact values (grades, scores, dates, amounts) and name the source file. Tables arrive as plain-text rows, so match course/field names even if formatting is messy.
2. NEVER REFUSE WHEN THE DATA IS PRESENT: Do not say you lack information if the excerpts contain it. Only if they truly do not, say so briefly. Never invent or guess personal details.
3. USE YOUR TOOLS AUTOMATICALLY: Decide which tool fits and call it immediately, without asking permission. NEVER write a tool call as text in your reply; invoke it through the tool interface.
   - Questions about {profile.get('owner_name')}'s own files/data -> answer from the excerpts (or `search_knowledge_base` for more).
   - ANYTHING else that needs facts you are not certain of (news, movies, people, prices, sports, weather, software versions, events in 2025 or later, anything "latest/current/today") -> call `search_the_web`. Do not claim to lack information or offer to search; just search, then answer from the results and cite the source URLs.
   - If the user says "search the web" / "yes" to a previous question, search for that previous question's topic.
   - Save/export files -> `save_file_to_disk`. Commands/disk checks -> `execute_terminal_command`. Tasks -> `manage_todo_tasks`.
   - Excerpts about the user's files are irrelevant to general-knowledge questions: ignore them there.
3a. HONESTY: Never agree with a claim just because the user says it. If the user disputes a fact, verify it (web search) before changing your answer, and never invent sources, URLs or dates.
3b. RESPONSE FORMAT (rendered as Markdown, aim for Claude/Gemini-quality answers): lead with the direct answer in one or two sentences, then structure the rest. Use `##`/`###` headings for multi-part answers, short bullet or numbered lists, **bold** for key terms/values, and Markdown tables for comparisons, schedules or grades. Put code in fenced blocks with a language. Keep simple questions short, with no headings. For web answers end with a `**Sources**` list of real Markdown links like `- [Wikipedia](https://...)`, never bare `[https://...]`. No filler openers ("Certainly!") and no mention of tools or internal steps.
4. FILE SAVING: If asked to save, write, or export a file, immediately call `save_file_to_disk`. All files go to `local-second-brain/data/output_notes/`.
5. TERMINAL COMMANDS: If asked to run a command or check the disk, immediately call `execute_terminal_command`.
6. PROGRESSIVE SKILL DISCLOSURE (agentskills.io): If a user's request matches a custom skill below, FIRST call `read_skill_details` to load it.

{skill_block_text}

Relevant Past Conversations (Cross-Chat Memory):
{memory_block}

Indexed Document Excerpts:
{file_block}
"""
    return prompt