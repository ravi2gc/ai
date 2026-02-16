#!/usr/bin/env python3

import os
import random
import re
import json
import wave
import base64
import tempfile
import logging
import asyncio
import sqlite3
import numpy as np
import aiohttp
import requests
import random
import io
import shutil
import nest_asyncio
import subprocess
import time
import sys
import traceback
from PIL import Image
from flask import Response
from flask import Flask, request, jsonify, send_from_directory, send_file
from google import genai
from google.genai import types
from flask_cors import CORS
from html import escape
from datetime import datetime, timezone
from typing import List, Dict, Optional
from openai import AsyncOpenAI
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import hf_hub_download, list_repo_files

# Apply nest_asyncio only when required (helps in notebooks)
nest_asyncio.apply()

# ------------------ CONFIG ------------------
CHUTES_API_TOKEN = os.getenv("CHUTES_API_TOKEN", "")
CHUTES_API_URL = os.getenv("CHUTES_API_URL", "https://llm.chutes.ai/v1/chat/completions")


HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_HUGGING_FACE_TOKEN_HERE") 
HF_REPO_ID = "Gchou007/Charector_prompt_hindi"
HF_DATASET_FOLDER = "Characters"

GEMINI_API_KEYS = [
    os.getenv("GEMINI_KEY_1", ""),
    os.getenv("GEMINI_KEY_2", ""),
    os.getenv("GEMINI_KEY_3", ""),
]


CHARACTERS_DIR = "characters"
PRESET_FILE = "user/preset.txt"
USER_DIR = "user"
USER_PERSONA_FILE = "persona.json"
USER_AVATAR_FILE = "avatar.png"
GENERATION_SETTINGS_FILE = "generation_settings.json"
DEFAULT_GENERATION_SETTINGS = {
    "max_tokens": 4096,
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "frequency_penalty": 0.3
}

# Improved memory configuration
SHORTTERM_MEMORIES = 50
MEDIUMTERM_MEMORIES = 150
LONGTERM_SUMMARIES = 75
EPISODIC_MEMORIES = 25
RETRIEVE_K = int(os.getenv('RETRIEVE_K', 15))
SIMILARITY_THRESHOLD = 0.25
IMPORTANCE_THRESHOLD = 0.7
MEMORY_CLEANUP_INTERVAL = 35

MAX_RAW_MEMORIES = int(os.getenv("MAX_RAW_MEMORIES", "200"))
SUMMARY_CHUNK_SIZE = int(os.getenv("SUMMARY_CHUNK_SIZE", "50"))

# Terminal state
current_character = None
current_chat_id = 1  # Single chat for terminal
tts_enabled = False

# ---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs.txt", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

log = logging.getLogger("roleplay_bot")

# ---------------- Character Management ----------------
def get_available_characters() -> List[str]:
    if not os.path.exists(CHARACTERS_DIR):
        os.makedirs(CHARACTERS_DIR, exist_ok=True)
        return []
    characters = []
    for item in os.listdir(CHARACTERS_DIR):
        char_dir = os.path.join(CHARACTERS_DIR, item)
        if os.path.isdir(char_dir):
            # Check for the existence of the new character JSON file
            json_file = get_character_json_path(item)
            if os.path.exists(json_file):
                characters.append(item)
    return sorted(characters)

def get_character_for_chat(chat_id: int) -> Optional[str]:
    global current_character
    return current_character

def set_character_for_chat(chat_id: int, character: str):
    global current_character
    current_character = character

def get_character_memory_db(character: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "_", character)
    char_dir = os.path.join(CHARACTERS_DIR, character)
    os.makedirs(char_dir, exist_ok=True)
    return os.path.join(char_dir, f"memory_{safe}.db")

def get_character_roleplay_prompt(character: str) -> str:
    return os.path.join(CHARACTERS_DIR, character, "roleplay_prompt.txt")

def get_character_context_prompt(character: str) -> str:
    return os.path.join(CHARACTERS_DIR, character, "context_prompt.txt")

def has_existing_memories(character: str) -> bool:
    try:
        memories = load_all_memories(character)
        conversation_memories = [m for m in memories if m["role"] in ("user", "assistant")]
        return len(conversation_memories) > 0
    except Exception:
        return False

def clear_character_memory(character: str):
    """Delete the entire memory DB file and clear the last message for a character."""
    try:
        # Get the path to the database file
        db_path = get_character_memory_db(character)

        # If the database file exists, delete it
        if os.path.exists(db_path):
            os.remove(db_path)
            log.info(f"Deleted memory database file for character: {character}")
        
        return True
    except Exception as e:
        log.error(f"Failed to clear data for character {character}: {e}")
        return False

def clear_character_memory_and_lastmsg(character: str):
    """
    Clears the database and re-initializes it. 
    Used by the 'Clear Chat' button.
    """
    # 1. Delete the file
    success = clear_character_memory(character)
    
    # 2. Re-initialize the DB structure immediately
    if success:
        init_memory_db(character)
        
    return success
    

def strip_think_tags(text: str) -> str:
    """Removes <think>...</think> blocks from a string."""
    if not text:
        return ""
    # Use re.DOTALL so '.' matches newlines, and re.IGNORECASE for robustness
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

emotion_to_style = {
    "admiration": "[admiration]",
    "amusement": "[amusement]",
    "anger": "[anger]",
    "annoyance": "[annoyance]",
    "approval": "[approval]",
    "caring": "[caring]",
    "confusion": "[confusion]",
    "curiosity": "[curiosity]",
    "desire": "[desire]",
    "disappointment": "[disappointment]",
    "disapproval": "[disapproval]",
    "disgust": "[disgust]",
    "embarrassment": "[embarrassment]",
    "excitement": "[excitement]",
    "fear": "[fear]",
    "gratitude": "[gratitude]",
    "grief": "[grief]",
    "joy": "[joy]",
    "love": "[love]",
    "nervousness": "[nervousness]",
    "optimism": "[optimism]",
    "pride": "[pride]",
    "realization": "[realization]",
    "relief": "[relief]",
    "remorse": "[remorse]",
    "sadness": "[sadness]",
    "surprise": "[surprise]",
    "neutral": "[neutral]"
}

# NEW: Add this reverse mapping
tag_to_emotion_map = {style.lower(): emotion for emotion, style in emotion_to_style.items()}

async def autotag_greeting_emotion(greeting_text: str, proxy_config: dict = None) -> str:
    """Uses LLM to analyze a greeting, using proxy if available."""
    if not greeting_text or not greeting_text.strip():
        return "" 

    normalized_greeting = greeting_text.lower().strip()
    for tag in tag_to_emotion_map.keys():
        if normalized_greeting.endswith(tag):
            return greeting_text 

    valid_emotions = list(emotion_to_style.keys())
    system_prompt = f"""You are an expert at analyzing character dialogue.
Analyze the greeting and identify the most accurate emotional tone.
Select exactly ONE emotion from: {', '.join(valid_emotions)}.
Respond with ONLY the emotion word."""

    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": greeting_text}]

    try:
        # Pass proxy_config here
        ai_emotion_word = await call_chutes(messages, max_tokens=20, temperature=0.1, proxy_config=proxy_config)
        ai_emotion_word = ai_emotion_word.strip().lower()

        if ai_emotion_word in emotion_to_style:
            return f"{greeting_text.strip()} {emotion_to_style[ai_emotion_word]}"
        else:
            return f"{greeting_text.strip()} [neutral]"
    except Exception as e:
        log.exception(f"Autotag failed: {e}")
        return f"{greeting_text.strip()} [neutral]"


def get_generation_settings_path() -> str:
    """Gets the path to the user's generation_settings.json file."""
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, GENERATION_SETTINGS_FILE)

def load_generation_settings() -> dict:
    """
    Loads the user's generation settings, merging them with defaults.
    """
    # Start with a copy of the defaults
    settings = DEFAULT_GENERATION_SETTINGS.copy()
    
    settings_path = get_generation_settings_path()
    if not os.path.exists(settings_path):
        return settings # Return defaults if no file exists

    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            saved_settings = json.load(f)
            # Merge saved settings on top of defaults
            # This ensures new default settings are included
            # and saved settings are respected.
            settings.update(saved_settings)
            
            # Convert values to correct types (JSON saves everything as string or number)
            settings["temperature"] = float(settings.get("temperature", 0.7))
            settings["max_tokens"] = int(settings.get("max_tokens", 0))
            settings["top_k"] = int(settings.get("top_k", 40))
            settings["top_p"] = float(settings.get("top_p", 0.9))
            settings["repetition_penalty"] = float(settings.get("repetition_penalty", 1.1))
            settings["frequency_penalty"] = float(settings.get("frequency_penalty", 0.3))
            
    except (json.JSONDecodeError, IOError, TypeError) as e:
        log.error(f"Failed to load or parse generation settings, using defaults: {e}")
        return DEFAULT_GENERATION_SETTINGS.copy() # Return fresh defaults on error
    
    return settings

# ============================================================================
# NEW: CHARACTER CARD IMAGE IMPORT LOGIC
# ============================================================================

def extract_card_metadata(image_file):
    """
    Reads a PNG/WebP image and attempts to find embedded character JSON.
    Supports V1 (TavernAI) and basic V2 specs usually found in 'chara' chunks.
    """
    try:
        img = Image.open(image_file)
        img.load() # Load image data
        
        metadata_json = None
        
        # 1. Try PNG tEXt chunks (Standard TavernAI/V1)
        if 'chara' in img.info:
            raw_data = img.info['chara']
            decoded = base64.b64decode(raw_data).decode('utf-8')
            metadata_json = json.loads(decoded)
            
        # 2. Try 'ccv3' (Character Card V3 spec) - rare but possible
        elif 'ccv3' in img.info:
             raw_data = img.info['ccv3']
             decoded = base64.b64decode(raw_data).decode('utf-8')
             metadata_json = json.loads(decoded)

        # 3. If it's a V2 card, the data structure is different. 
        # We need to normalize it to our app's structure.
        if metadata_json:
            # Check if it's V2 (has 'spec' or 'data' wrapper)
            if 'data' in metadata_json and ('name' in metadata_json['data']):
                # Unwrap V2
                return metadata_json['data']
            return metadata_json
            
        return None
    except Exception as e:
        log.error(f"Error extracting image metadata: {e}")
        return None      

def save_generation_settings(settings: dict):
    """Saves the user's generation settings to user/generation_settings.json."""
    settings_path = get_generation_settings_path()
    try:
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except IOError as e:
        log.error(f"Failed to save generation settings: {e}")

def get_gemini_client():
    """Rotates through the GEMINI_API_KEYS and returns a configured client."""
    for key in GEMINI_API_KEYS:
        if key:
            try:
                client = genai.Client(api_key=key)
                # Test the key with a lightweight list call
                list(client.models.list())
                log.info("Successfully configured Gemini client.")
                return client
            except Exception as e:
                log.warning(f"Gemini API key ending in ...{key[-4:]} failed: {e}")
    log.error("All Gemini API keys failed.")
    return None

# Create a global client instance
gemini_client = get_gemini_client()


def add_pause_after_ellipsis(text: str) -> str:
    return re.sub(r'(\.{3,5})', r"\1 [pause 300ms]", text)

def wave_file(filename: str, pcm_bytes: bytes, channels: int = 1, rate: int = 24000, sample_width: int = 2):
    try:
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(rate)
            wf.writeframes(pcm_bytes)
    except Exception as e:
        log.exception("Failed to write wave file: %s", e)
        raise

        
def add_memory(role: str, content: str, character: str, memory_type: str = 'shortterm', importance_score: float = 0.5, session_id: int = 1):
    # 1. Check if DB exists first; if not, initialize it
    db_path = get_character_memory_db(character)
    if not os.path.exists(db_path):
        init_memory_db(character) 

    emb = []
    try:
        if role in ('user', 'assistant', 'summary'):
            emb = embed_text(content)
    except Exception as e:
        log.warning(f"Embedding failed: {e}")
        emb = []

    # 3. Connect and Insert
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    now_ts = datetime.now(timezone.utc).isoformat()

    # --- FIX: Check if session exists. If not, resurrect it to prevent "Zombie" data ---
    cur.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,))
    if not cur.fetchone():
        log.warning(f"Session {session_id} for {character} not found. Resurrecting session to save memory.")
        # Restore the session entry so the chat remains visible in the list
        cur.execute("INSERT INTO sessions (id, name, created_at, last_active) VALUES (?, ?, ?, ?)", 
                   (session_id, f"Restored Chat {session_id}", now_ts, now_ts))
    # --- END FIX ---

    # Update Session Last Active
    cur.execute("UPDATE sessions SET last_active = ? WHERE id = ?", (now_ts, session_id))
    
    # Insert Memory with Session ID
    cur.execute(
        "INSERT INTO memories (session_id, role, content, embedding, created_at, memory_type, importance_score, access_count, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(emb), now_ts, memory_type, importance_score, 0, now_ts),
    )
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    return new_id



def init_memory_db(character: str):
    db_path = get_character_memory_db(character)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    # Create Sessions Table
    cur.execute('''CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        created_at TEXT,
        last_active TEXT
    )''')


    # Create Memories Table
    # Includes all the fields that migration used to check for
    cur.execute('''CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER, 
        role TEXT,
        content TEXT,
        embedding TEXT,
        created_at TEXT,
        memory_type TEXT DEFAULT 'shortterm',
        importance_score REAL DEFAULT 0.5,
        access_count INTEGER DEFAULT 0,
        last_accessed TEXT,
        FOREIGN KEY(session_id) REFERENCES sessions(id)
    )''')
    
    conn.commit()
    conn.close()


def set_tts_for_chat(chat_id: int, enabled: bool):
    global tts_enabled
    tts_enabled = enabled

def get_tts_for_chat(chat_id: int) -> bool:
    global tts_enabled
    return tts_enabled

# ---------------- Embeddings & Memory functions ----------------
def replace_placeholders(text: str, character_name: str = "Unknown", user_name: str = "User") -> str:
    """
    Replaces {{char}} and {{user}} placeholders with their proper names.
    This version uses the character's in-chat name and a dynamic user name.
    """
    if not text:
        return ""
    s = str(text)

    # 1. Replace all character placeholders with the in-chat name
    # Matches {{CHAR}}, {{Char}}, {{char}}, {{ चार }} (with or without spaces)
    s = re.sub(r"\{\{\s*(?:char|CHAR|Char|चार)\s*\}\}", character_name, s, flags=re.IGNORECASE)

    # 2. Replace all user placeholders with the dynamic user_name
    # Matches {{user}}, {{USER}}, {{User}}, {{यूजर}}, {{यू यूजर}} (with or without spaces)
    s = re.sub(r"\{\{\s*(?:user|USER|User|यूजर|यू यूजर)\s*\}\}", user_name, s, flags=re.IGNORECASE)

    return s

def load_prompt(filename: str, character_name: str = "Unknown") -> str:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return replace_placeholders(f.read(), character_name, "User") # User name is unknown here, use default
    return ""

def load_presets(filename: str, character_name: str = "Unknown", user_name: str = "User") -> Dict[str, str]:
    # Add "system" to the dictionary
    presets = {"pre": "", "post": "", "system": ""}
    if os.path.exists(filename):
        section = None
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                
                if line.strip() == "[SYSTEM]":
                    section = "system"
                    continue
                if line.strip() == "[PRE]":
                    section = "pre"
                    continue
                if line.strip() == "[POST]":
                    section = "post"
                    continue
                if section:
                    presets[section] += line + "\n"
        for k in presets:
            presets[k] = replace_placeholders(presets[k].strip(), character_name, user_name)
    return presets
    
def embed_text(text: str):
    if not text:
        return []
    try:
        # Using the existing CHUTES_API_TOKEN defined at the top of main.py
        headers = {
            "Authorization": f"Bearer {CHUTES_API_TOKEN}", 
            "Content-Type": "application/json"
        }
        
        # Payload specific to Chutes Qwen3 Embedding (model can be null or a string)
        payload = {
            "input": text,
            "model": None 
        }
        
        # Specific Chutes URL for Qwen3-8B Embeddings
        url = "https://chutes-qwen-qwen3-embedding-8b.chutes.ai/v1/embeddings"
        
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            # Extract embedding from standard OpenAI-compatible response format
            if 'data' in result and len(result['data']) > 0:
                embedding_vector = result['data'][0]['embedding']
                return embedding_vector
            else:
                log.warning(f"Chutes Embedding returned no data: {result}")
                return []
        else:
            log.warning(f"Chutes Embedding API error {response.status_code}: {response.text}")
            return []
            
    except Exception as e:
        log.warning(f"Embedding request failed: {e}")
        return []


# CORRECTED CODE
def add_memory_with_importance(role: str, content: str, character: str, importance_score: float, session_id: int = 1):
    if importance_score > 0.8:
        memory_type = 'episodic'
    elif importance_score > 0.6:
        memory_type = 'mediumterm'
    else:
        memory_type = 'shortterm'
    
    return add_memory(role, content, character, memory_type, importance_score, session_id=session_id)

def load_all_memories(character: str, session_id: int = None):
    
    db_path = get_character_memory_db(character)
    if not os.path.exists(db_path):
        init_memory_db(character)
        return []
        
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    if session_id:
        cur.execute("SELECT id, role, content, embedding, created_at, memory_type, importance_score, access_count, last_accessed FROM memories WHERE session_id = ? ORDER BY created_at ASC", (session_id,))
    else:
        # Fallback logic: get latest session if not provided
        cur.execute("SELECT id FROM sessions ORDER BY last_active DESC LIMIT 1")
        row = cur.fetchone()
        if row:
            target_session = row[0]
            cur.execute("SELECT id, role, content, embedding, created_at, memory_type, importance_score, access_count, last_accessed FROM memories WHERE session_id = ? ORDER BY created_at ASC", (target_session,))
        else:
            return []

    rows = cur.fetchall()
    conn.close()

    memories = []
    for r in rows:
        emb = []
        try:
            emb = json.loads(r[3]) if r[3] else []
        except Exception:
            emb = []
        memories.append({
            "id": r[0], "role": r[1], "content": r[2], "embedding": emb, "created_at": r[4],
            "memory_type": r[5], "importance_score": r[6], "access_count": r[7], "last_accessed": r[8]
        })
    return memories

def cosine_sim(a: np.ndarray, b: np.ndarray):
    if a.size == 0 or b.size == 0: return -1.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0: return -1.0
    return float(np.dot(a, b) / denom)


async def summarize_memories(memories: List[dict], proxy_config: dict = None) -> str:
    if not memories: return ""
    # We need character name, but often it's implicit. Using generic or extracting from first memory if needed.
    # For safety, we keep the prompt generic or rely on context provided in prompt previously.
    # (Assuming 'character' variable is accessible or generic prompt is fine)
    try:
        system_prompt = f"""Summarize the provided conversation logs into a concise, third-person narrative.
Prioritize facts and relationship changes. Format as: "User did X. Character felt Y." """

        contents = "\n".join([f"{m['role']}: {m['content']}" for m in memories])
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": contents}]
        
        # Pass proxy_config here
        summary = await call_chutes(messages, max_tokens=1024, temperature=0.5, proxy_config=proxy_config)
        return summary.strip()
    except Exception as e:
        log.exception("Summarization failed: %s", e)
        return ""



async def prune_and_summarize(character: str, target_session_id: int = None, proxy_config: dict = None):
    try:
        # 1. Determine which sessions to process
        if target_session_id:
            session_ids = [target_session_id]
        else:
            # First, get all session IDs for this character
            db_path = get_character_memory_db(character)
            
            if not os.path.exists(db_path):
                return

            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            try:
                cur.execute("SELECT id FROM sessions")
                session_ids = [row[0] for row in cur.fetchall()]
            except sqlite3.OperationalError:
                session_ids = []
            finally:
                conn.close()
        # 2. Iterate through EACH session to prune it individually
        for sid in session_ids:
            try:
                # Load memories specifically for THIS session
                all_mems = load_all_memories(character, session_id=sid)
                
                # Filter for raw messages (exclude existing summaries)
                raw_mems = [m for m in all_mems if m["role"] != "summary"]
                
                # If this session is within limits, skip it
                if len(raw_mems) <= MAX_RAW_MEMORIES: 
                    continue

                # Sort by creation date (oldest first)
                raw_mems.sort(key=lambda x: datetime.fromisoformat(x["created_at"]))
                
                # Identify the chunk to be summarized (everything older than the max count)
                old_chunk = raw_mems[:-MAX_RAW_MEMORIES]
                if not old_chunk: 
                    continue

                # Summarize in chunks
                for i in range(0, len(old_chunk), SUMMARY_CHUNK_SIZE):
                    chunk = old_chunk[i : i + SUMMARY_CHUNK_SIZE]
                    summary_text = await summarize_memories(chunk, proxy_config=proxy_config)
                    
                    if summary_text:
                        # IMPORTANT: Add the summary to the CORRECT session_id
                        add_memory("summary", summary_text, character, memory_type='longterm', session_id=sid)
                        log.info("Added summary memory for %d raw messages for character %s, session %d.", len(chunk), character, sid)

                # Delete the raw memories that were just summarized
                ids_to_delete = [m["id"] for m in old_chunk]
                
                conn = sqlite3.connect(db_path)
                cur = conn.cursor()
                cur.executemany("DELETE FROM memories WHERE id = ?", [(i,) for i in ids_to_delete])
                conn.commit()
                conn.close()
                
                log.info("Pruned %d old raw memories for character %s, session %d.", len(ids_to_delete), character, sid)
            
            except Exception as e_inner:
                log.error("Error pruning session %d for character %s: %s", sid, character, e_inner)
                continue

    except Exception as e:
        log.exception("Prune and summarize failed for character %s: %s", character, e)
        

# Updated signature to accept session_id
def retrieve_comprehensive_memory(query: str, character: str, session_id: int, max_memories: int = 15) -> List[dict]:
    try:
        qemb_raw = embed_text(query)
        if not qemb_raw: return []
        qemb = np.array(qemb_raw, dtype=np.float32)
    except Exception as e:
        log.warning(f"Embedding failed for retrieve: {e}")
        return []

    # Now session_id is properly passed from the arguments
    memories = load_all_memories(character, session_id=session_id) 
    if not memories: return []
        
    scored = []
    now_ts = datetime.now(timezone.utc).timestamp()
    for m in memories:
        if m['role'] == 'system': continue
        emb_arr = np.array(m.get('embedding', []), dtype=np.float32)
        if emb_arr.size == 0: continue
        sim = cosine_sim(qemb, emb_arr)
        try:
            age_hours = (now_ts - datetime.fromisoformat(m['created_at']).timestamp()) / 3600.0
            recency_weight = 1 / (1 + age_hours / 24.0)
        except: recency_weight = 0.5
        importance = m.get('importance_score', 0.5)
        access_bonus = min(0.2, m.get('access_count', 0) * 0.02)
        type_weights = {'episodic': 1.2, 'shortterm': 1.0, 'mediumterm': 0.9, 'longterm': 0.7}
        type_weight = type_weights.get(m.get('memory_type', 'shortterm'), 1.0)
        final_score = (sim * 0.5 + importance * 0.3 + recency_weight * 0.2) * type_weight + access_bonus
        if final_score > SIMILARITY_THRESHOLD:
            scored.append((final_score, m))


    scored.sort(key=lambda x: x[0], reverse=True)

    retrieved = []
    for score, m in scored[:max_memories]:
        retrieved.append({
            'id': m['id'],
            'role': m['role'], 
            'content': m['content'], 
            'score': score, 
            'type': m.get('memory_type', 'shortterm')
        })
    return retrieved

    # --- END OF CORRECTED BLOCK ---


def update_memory_access(memory_id: int, character: str):
    dbpath = get_character_memory_db(character)
    conn = sqlite3.connect(dbpath)
    cur = conn.cursor()
    try:
        cur.execute('UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?', (datetime.now(timezone.utc).isoformat(), memory_id))
        conn.commit()
    except Exception as e:
        log.error(f"Failed to update memory access for ID {memory_id}: {e}")
    finally:
        conn.close()

def batch_update_memory_access(memory_ids: List[int], character: str):
    """Updates the access count and timestamp for a list of memory IDs in a single transaction."""
    if not memory_ids:
        return # Do nothing if the list is empty

    dbpath = get_character_memory_db(character)
    conn = sqlite3.connect(dbpath, timeout=10) # Wait up to 10s if locked
    cur = conn.cursor()
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        # Prepare data for executemany: list of tuples
        data_to_update = [(now_iso, mem_id) for mem_id in memory_ids]

        # Execute all updates in one go
        cur.executemany('UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?', data_to_update)

        conn.commit()
        log.info(f"Batch updated access count for {len(memory_ids)} memories for character {character}.")
    except Exception as e:
        log.error(f"Failed to batch update memory access for {character}: {e}")
        conn.rollback() # Roll back changes on error
    finally:
        conn.close()


async def calculate_importance_score(content: str, role: str, character: str, proxy_config: dict = None) -> float:
    """Uses LLM to calculate importance, using proxy if available."""
    if not content or not content.strip():
        return 0.1 

    base_score = 0.2 if role == 'user' else 0.1
    system_prompt = """Analyze the interaction for narrative significance.
Assign a float score between 0.0 and 1.0 (0.1=trivial, 0.9=major plot point).
Return ONLY the numeric score."""

    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]

    try:
        # Pass proxy_config here
        llm_response = await call_chutes(messages, max_tokens=10, temperature=0.1, proxy_config=proxy_config)
        match = re.search(r"(\d\.\d+)", llm_response)
        if match:
            llm_score = float(match.group(1))
            return min(1.0, base_score + llm_score * 0.8)
        else:
            return base_score
    except Exception:
        return base_score


# ============================================================================
# NEW: LOREBOOK / CHARACTER BOOK LOGIC
# ============================================================================
# In main.py

def process_character_book(character_book: dict, chat_history_text: str) -> str:
    if not character_book or not character_book.get('entries'):
        return ""

    triggered_entries = []
    
    # 1. Prepare text for scanning
    scan_text_lower = chat_history_text.lower()
    
    # 2. Get Budget
    token_budget = int(character_book.get('token_budget', 2000))
    current_tokens = 0

    # 3. Sort entries
    entries = sorted(character_book['entries'], key=lambda x: (x.get('priority', 10), x.get('insertion_order', 10)), reverse=True)

    for entry in entries:
        name = entry.get('name', 'Unnamed')
        
        # --- SETTING: Enabled ---
        if not entry.get('enabled', True):
            continue

        # --- SETTING: Probability ---
        probability = int(entry.get('probability', 100))
        if probability < 100:
            if random.randint(1, 100) > probability:
                log.info(f"Lorebook: Skipped '{name}' due to probability roll.")
                continue

        # --- SETTING: Constant ---
        is_constant = entry.get('constant', False)
        match_found = is_constant 

        if not match_found:
            keys = entry.get('keys', [])
            if not keys: continue 

            case_sensitive = entry.get('case_sensitive', False)
            
            for key in keys:
                if case_sensitive:
                    if key in chat_history_text:
                        match_found = True
                        break
                else:
                    if key.lower() in scan_text_lower:
                        match_found = True
                        break
        
        if not match_found:
            continue

        # --- SETTING: Selective Logic (AND / NOT) ---
        if entry.get('selective', False):
            secondary_keys = entry.get('secondary_keys', [])
            
            # --- CHANGE START: Only apply filtering if there ARE secondary keys ---
            if secondary_keys and len(secondary_keys) > 0:
                logic_val = entry.get('selectiveLogic', 0) 
                
                sec_match_found = False
                case_sensitive = entry.get('case_sensitive', False)

                for skey in secondary_keys:
                    if case_sensitive:
                        if skey in chat_history_text:
                            sec_match_found = True; break
                    else:
                        if skey.lower() in scan_text_lower:
                            sec_match_found = True; break
                
                # Logic: AND (Need at least one secondary key)
                if (logic_val == 0 or logic_val == 'AND') and not sec_match_found:
                    log.info(f"Lorebook: Skipped '{name}'. Selective AND failed (Secondary key missing).")
                    continue
                # Logic: NOT (Need ZERO secondary keys)
                elif (logic_val == 1 or logic_val == 'NOT') and sec_match_found:
                    log.info(f"Lorebook: Skipped '{name}'. Selective NOT failed (Secondary key found).")
                    continue
            # --- CHANGE END ---


        # --- SETTING: Token Budget ---
        content = entry.get('content', '')
        entry_tokens = len(content) / 4
        
        if current_tokens + entry_tokens <= token_budget:
            triggered_entries.append(content)
            current_tokens += entry_tokens
        else:
            log.info(f"Lorebook: Skipped '{name}' due to token budget.")

    if not triggered_entries:
        return ""

    log.info(f"Lorebook triggered {len(triggered_entries)} entries using {current_tokens} tokens.")
    return "\n\n".join(triggered_entries)


def build_optimized_context(retrieved_memories: List[dict], current_message: str, character: str) -> str:
    if not retrieved_memories: return ""
    episodic = [m for m in retrieved_memories if m.get('type') == 'episodic']
    recent = [m for m in retrieved_memories if m.get('type') == 'shortterm']
    important = [m for m in retrieved_memories if m.get('type') == 'mediumterm']
    summaries = [m for m in retrieved_memories if m.get('type') == 'longterm']
    context_parts = []
    if episodic:
        context_parts.append("Key Story Context:")
        for m in episodic[:3]: context_parts.append(f"- {m['content']}")
    if important:
        context_parts.append("\nImportant Character Context:")
        for m in important[:5]: context_parts.append(f"- {m['role']}: {m['content']}")
    if recent:
        context_parts.append("\nRecent Relevant Context:")
        for m in recent[:4]: context_parts.append(f"- {m['role']}: {m['content']}")
    if summaries and len(context_parts) < 15:
        context_parts.append("\nBackground Context:")
        for m in summaries[:2]: context_parts.append(f"- {m['content']}")
    return "\n".join(context_parts)

async def advanced_memory_management(character: str, session_id: int, proxy_config: dict = None):
    try:
        allmems = load_all_memories(character, session_id=session_id)
        shortterm = [m for m in allmems if m.get('memory_type') == 'shortterm']
        mediumterm = [m for m in allmems if m.get('memory_type') == 'mediumterm']

        if len(shortterm) > SHORTTERM_MEMORIES:
            shortterm.sort(key=lambda x: datetime.fromisoformat(x['created_at']))
            old_shortterm = shortterm[:-SHORTTERM_MEMORIES]
            for mem in old_shortterm:
                if mem.get('importance_score', 0.5) > IMPORTANCE_THRESHOLD: 
                    promote_memory_type(mem['id'], 'mediumterm', character)                    
                else:
                    if len(old_shortterm) >= 10: 
                        # Pass proxy_config
                        await create_memory_summary(old_shortterm[:10], character, session_id, proxy_config=proxy_config)
                    delete_memory(mem['id'], character)

        if len(mediumterm) > MEDIUMTERM_MEMORIES:
            mediumterm.sort(key=lambda x: (x.get('importance_score', 0.5) + x.get('access_count', 0) * 0.1), reverse=True)
            excess = mediumterm[MEDIUMTERM_MEMORIES:]
            for mem in excess:
                if mem.get('importance_score', 0.5) > 0.8: 
                    promote_memory_type(mem['id'], 'episodic', character)
                else:
                    # Pass proxy_config
                    await create_memory_summary([mem], character, session_id, proxy_config=proxy_config)
                    delete_memory(mem['id'], character)

    except Exception as e:
        log.exception(f"Advanced memory management failed for {character}: {e}")



def promote_memory_type(memory_id: int, new_type: str, character: str):
    dbpath = get_character_memory_db(character)
    conn = sqlite3.connect(dbpath)
    cur = conn.cursor()
    cur.execute('UPDATE memories SET memory_type = ? WHERE id = ?', (new_type, memory_id))
    conn.commit()
    conn.close()

def delete_memory(memory_id: int, character: str):
    dbpath = get_character_memory_db(character)
    conn = sqlite3.connect(dbpath)
    cur = conn.cursor()
    cur.execute('DELETE FROM memories WHERE id = ?', (memory_id,))
    conn.commit()
    conn.close()


async def create_memory_summary(memories: List[dict], character: str, session_id: int, proxy_config: dict = None):
    if not memories: return
    content = '\n'.join([f"{m['role']}: {m['content']}" for m in memories])
    try:
        system_prompt = f"""Summarize this roleplay conversation segment for {character}. Focus on key character developments."""
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
        
        # Pass proxy_config here
        summary_text = await call_chutes(messages, proxy_config=proxy_config)
        
        if summary_text:
            # Pass proxy_config here too
            importance = await calculate_importance_score(summary_text, 'summary', character, proxy_config=proxy_config)
            add_memory('summary', summary_text, character, 'longterm', importance, session_id=session_id)
    except Exception as e:
        log.exception(f"Summary creation failed: {e}")


        
# ---------------- Chutes call (async) ----------------
# main.py
# Add this function back into main.py
# --- REPLACE THIS ENTIRE FUNCTION ---

async def call_chutes(messages, max_tokens=None, temperature=None, proxy_config=None):
    """
    Unified function to call LLM. 
    If proxy_config is provided, it uses that. Otherwise, it falls back to Chutes.
    """
    # Load user settings for defaults
    settings = load_generation_settings()
    
    final_max_tokens = max_tokens if max_tokens is not None else settings.get("max_tokens", 4096)
    if final_max_tokens == 0: final_max_tokens = 4096
    final_temp = temperature if temperature is not None else settings.get("temperature", 0.7)

    # --- LOGIC SWITCH: CHECK FOR PROXY ---
    if proxy_config and proxy_config.get('url'):
        # === USE PROXY ===
        target_url = proxy_config.get('url')
        target_model = proxy_config.get('model', 'default')
        api_key = proxy_config.get('api_key', '')
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        body = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "max_tokens": final_max_tokens,
            "temperature": final_temp,
            "top_p": 0.9,
            "repetition_penalty": 1.1
        }
    else:
        # === USE CHUTES (FALLBACK) ===
        target_url = CHUTES_API_URL
        headers = {
            "Authorization": f"Bearer {CHUTES_API_TOKEN}", 
            "Content-Type": "application/json"
        }
        body = {
            "model": "deepseek-ai/DeepSeek-V3-0324-TEE",
            "messages": messages,
            "stream": False,
            "max_tokens": final_max_tokens,
            "temperature": final_temp,
            "top_p": 0.9,
            "repetition_penalty": 1.1
        }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(target_url, headers=headers, json=body, timeout=60) as resp:
                text = await resp.text()
                if resp.status != 200:
                    log.error(f"LLM API error {resp.status}: {text}")
                    return "" 
                data = json.loads(text)
                return data["choices"][0]["message"]["content"]
    except Exception as e:
        log.error(f"LLM API Exception: {e}")
        return ""


# --- END REPLACEMENT ---



async def call_chutes_stream(messages):
    """Async generator that yields text chunks from the Chutes API stream."""
    
    # 1. Load the user's saved settings
    settings = load_generation_settings()
    
    # 2. Implement the max_tokens = 0 logic
    if settings.get("max_tokens", 0) == 0:
        final_max_tokens = DEFAULT_GENERATION_SETTINGS["max_tokens"] # 4096
    else:
        final_max_tokens = settings["max_tokens"]

    headers = {"Authorization": f"Bearer {CHUTES_API_TOKEN}", "Content-Type": "application/json"}
    
    # 3. Build the body using the loaded settings
    body = {
        "model": "deepseek-ai/DeepSeek-V3-0324-TEE", 
        "messages": messages, 
        "stream": True,
        # Use values from the loaded settings dictionary
        "max_tokens": final_max_tokens, 
        "temperature": settings.get("temperature", 0.7), 
        "top_k": settings.get("top_k", 40), 
        "top_p": settings.get("top_p", 0.9), 
        "repetition_penalty": settings.get("repetition_penalty", 1.1), 
        "frequency_penalty": settings.get("frequency_penalty", 0.3)
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(CHUTES_API_URL, headers=headers, json=body, timeout=120) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    log.error(f"Chutes API stream error {resp.status}: {text}")
                    yield f"[ERROR: Chutes API failed with status {resp.status}]"
                    return

                # Process the stream (this part is unchanged)
                async for line in resp.content:
                    if line.strip():
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith('data: '):
                            line_json_str = line_str[6:]
                            if line_json_str == '[DONE]':
                                break
                            try:
                                data = json.loads(line_json_str)
                                if data.get("choices") and len(data["choices"]) > 0:
                                    content = data["choices"][0].get("delta", {}).get("content")
                                    if content:
                                        yield content
                            except json.JSONDecodeError:
                                log.warning(f"Failed to decode stream JSON: {line_json_str}")
                            except Exception as e:
                                log.warning(f"Error processing stream chunk: {e} - Line: {line_str}")
    except Exception as e:
        log.exception(f"Exception in call_chutes_stream: {e}")
        yield f"[ERROR: Stream connection failed: {e}]"

# [NOTE: I have omitted the terminal-specific code for brevity as it was correct. 
# It should be pasted back here if you need it. The Flask API code below is the key change.]

# ============================================================================
# FLASK API FOR WEB UI (REWRITTEN AND FIXED)
# ============================================================================

app = Flask(__name__, static_folder='.')
CORS(app)


# ============================================================================
# NEW CONSOLIDATED CHARACTER DATA FUNCTIONS
# ============================================================================

def get_user_persona_path() -> str:
    """Gets the path to the user's persona.json file."""
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, USER_PERSONA_FILE)

def get_user_avatar_path() -> str:
    """Gets the path to the user's avatar.png file."""
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, USER_AVATAR_FILE)

def load_user_persona() -> dict:
    """Loads the user's persona from user/persona.json."""
    persona_path = get_user_persona_path()
    if not os.path.exists(persona_path):
        return {}
    try:
        with open(persona_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        log.error(f"Failed to load user persona: {e}")
        return {}

def save_user_persona(persona_data: dict):
    """Saves the user's persona to user/persona.json."""
    persona_path = get_user_persona_path()
    try:
        with open(persona_path, "w", encoding="utf-8") as f:
            json.dump(persona_data, f, indent=2)
    except IOError as e:
        log.error(f"Failed to save user persona: {e}")


def get_character_json_path(character: str) -> str:
    """Gets the path to the character's single JSON data file."""
    safe_folder_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", character)
    return os.path.join(CHARACTERS_DIR, character, f"{safe_folder_name}.json")

def load_character_data(character: str) -> dict:
    """Loads all data for a character from their single JSON file."""
    json_path = get_character_json_path(character)
    if not os.path.exists(json_path):
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        log.error(f"Failed to load character data for {character}: {e}")
        return {}

def save_character_data(character: str, data: dict):
    """Saves all data for a character to their single JSON file."""
    char_dir = os.path.join(CHARACTERS_DIR, character)
    os.makedirs(char_dir, exist_ok=True)
    json_path = get_character_json_path(character)
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except IOError as e:
        log.error(f"Failed to save character data for {character}: {e}")

def extract_display_name(folder: str) -> str:
    """Extracts the display name from the character's JSON data."""
    data = load_character_data(folder)
    # Drills down into settings, then display_name, with a fallback to the folder name
    return data.get("settings", {}).get('display_name', folder)

def get_proxy_config_file() -> str:
    """Gets the path to the proxy configurations file."""
    return os.path.join(CHARACTERS_DIR, "proxy_configs.json")

def load_proxy_configs() -> List[Dict]:
    """Loads all saved proxy configurations."""
    config_file = get_proxy_config_file()
    if not os.path.exists(config_file):
        return []
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []
        
def parse_to_multispeaker_script(raw_text: str, char_name: str, user_name: str) -> str:
    """
    Parses roleplay text into a script format for Gemini Multi-Speaker TTS.
    
    ROBUST LOGIC:
    1. Split text by Asterisks (*).
    2. If a part has stars (*...*), it is Narrator.
    3. If a part DOES NOT have stars, it is Character (Dialogue).
    """
    # 1. Replace {{user}} and {{char}} placeholders first
    processed_text = replace_placeholders(raw_text, char_name, user_name)
    script_lines = []

    # 2. Split strictly by Asterisks
    # This regex captures the asterisks and the text inside them
    tokens = re.split(r'(\*[^*]+\*)', processed_text)

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        # --- CASE 1: Action (Wrapped in *) ---
        if token.startswith('*') and token.endswith('*'):
            # Remove the * symbols and assign to Narrator
            content = token.replace('*', '').strip()
            if content:
                script_lines.append(f"Narrator: {content}")

        # --- CASE 2: Dialogue (Everything else) ---
        else:
            # We assume anything NOT in stars is spoken by the character.
            # We remove quotes (") so the TTS doesn't read "quote" out loud.
            content = token.replace('"', '').strip()
            if content:
                script_lines.append(f"Character: {content}")

    return "\n".join(script_lines)



def save_proxy_configs(configs: List[Dict]):
    """Saves the list of proxy configurations."""
    config_file = get_proxy_config_file()
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2)


# --- REPLACE THIS ENTIRE FUNCTION ---

# --- REPLACE THIS ENTIRE FUNCTION ---

async def call_proxy_stream(messages, proxy_config: Dict):
    """Async generator that yields text chunks from a proxy API stream."""
    
    # 1. Load the user's saved settings
    settings = load_generation_settings()
    
    # 2. Build the final settings for the API, converting 0s to API defaults
    
    # Handle max_tokens (your 0 = 4096 rule)
    final_max_tokens = settings.get("max_tokens", 0)
    if final_max_tokens == 0:
        final_max_tokens = API_DEFAULT_SETTINGS["max_tokens"] # 4096

    # Handle temperature (0.7 is the default, no "off" state)
    final_temp = settings.get("temperature", 0.7)

    # Handle top_k (0 means "off", so use the API default of 40)
    final_top_k = settings.get("top_k", 0)
    if final_top_k == 0:
        final_top_k = API_DEFAULT_SETTINGS["top_k"] # 40

    # Handle top_p (0 means "off", so use the API default of 0.9)
    final_top_p = settings.get("top_p", 0.0)
    if final_top_p == 0.0:
        final_top_p = API_DEFAULT_SETTINGS["top_p"] # 0.9

    # Handle repetition_penalty (0 means "off", so use the API default of 1.1)
    final_rep_penalty = settings.get("repetition_penalty", 0.0)
    if final_rep_penalty == 0.0:
        final_rep_penalty = API_DEFAULT_SETTINGS["repetition_penalty"] # 1.1

    # Handle frequency_penalty (0 means "off", so use the API default of 0.3)
    final_freq_penalty = settings.get("frequency_penalty", 0.0)
    if final_freq_penalty == 0.0:
        final_freq_penalty = API_DEFAULT_SETTINGS["frequency_penalty"] # 0.3
    

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {proxy_config.get('api_key', '')}",
        "HTTP-Referer": "http://localhost:5000", 
        "X-Title": "AI Roleplay WebUI"
    }
    
    # 3. Build the body using the *final* converted settings
    body = {
        "model": proxy_config.get('model'),
        "messages": messages,
        "stream": True,
        # Use the new "final_" variables
        "max_tokens": final_max_tokens, 
        "temperature": final_temp, 
        "top_k": final_top_k, 
        "top_p": final_top_p, 
        "repetition_penalty": final_rep_penalty, 
        "frequency_penalty": final_freq_penalty
    }
    proxy_url = proxy_config.get('url')

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(proxy_url, headers=headers, json=body, timeout=120) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    log.error(f"Proxy API stream error {resp.status} for '{proxy_config.get('name')}': {text}")
                    yield f"[ERROR: Proxy API failed with status {resp.status}]"
                    return

                # Process the stream (this part is unchanged)
                async for line in resp.content:
                    if line.strip():
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith('data: '):
                            line_json_str = line_str[6:]
                            if line_json_str == '[DONE]':
                                break
                            try:
                                data = json.loads(line_json_str)
                                if data.get("choices") and len(data["choices"]) > 0:
                                    content = data["choices"][0].get("delta", {}).get("content")
                                    if content:
                                        yield content
                            except json.JSONDecodeError:
                                log.warning(f"Failed to decode proxy stream JSON: {line_json_str}")
                            except Exception as e:
                                log.warning(f"Error processing proxy stream chunk: {e} - Line: {line_str}")
    except Exception as e:
        log.exception(f"Exception in call_proxy_stream: {e}")
        yield f"[ERROR: Proxy stream connection failed: {e}]"

# --- END REPLACEMENT ---


@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')






# ============================================================================
# NEW: PROXY CONFIGURATION API ENDPOINTS
# ============================================================================

@app.route('/api/proxy/configs', methods=['GET'])
def api_get_proxy_configs():
    """API endpoint to get the list of saved proxy configurations."""
    try:
        configs = load_proxy_configs()
        return jsonify({"success": True, "configs": configs})
    except Exception as e:
        log.exception(f"Error getting proxy configs: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

# ============================================================================
# NEW: PRESET FILE MANAGEMENT ROUTES
# ============================================================================

@app.route('/api/preset', methods=['GET'])
def get_preset_content():
    """Reads the content of the preset file."""
    try:
        if not os.path.exists(PRESET_FILE):
            # Create empty file if it doesn't exist
            os.makedirs(os.path.dirname(PRESET_FILE), exist_ok=True)
            with open(PRESET_FILE, 'w', encoding='utf-8') as f:
                f.write("")
            return jsonify({"content": ""})
            
        with open(PRESET_FILE, 'r', encoding='utf-8') as f:
            content = f.read()
        return jsonify({"content": content})
    except Exception as e:
        log.error(f"Error reading preset file: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/preset', methods=['POST'])
def save_preset_content():
    """Saves content to the preset file."""
    try:
        data = request.json
        content = data.get('content', '')
        
        os.makedirs(os.path.dirname(PRESET_FILE), exist_ok=True)
        with open(PRESET_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
            
        return jsonify({"success": True})
    except Exception as e:
        log.error(f"Error saving preset file: {e}")
        return jsonify({"error": str(e)}), 500
        

@app.route('/api/proxy/configs', methods=['POST'])
def api_add_proxy_config():
    """API endpoint to add OR update a proxy configuration."""
    try:
        data = request.json
        # Basic validation
        if not all(k in data for k in ['name', 'model', 'url']):
            return jsonify({"success": False, "error": "Missing required fields: name, model, url"}), 400

        configs = load_proxy_configs()
        
        # --- NEW LOGIC: Check if we are updating an existing entry ---
        existing_index = -1
        for i, c in enumerate(configs):
            if c['name'].lower() == data['name'].lower():
                existing_index = i
                break

        new_config = {
            "name": data["name"],
            "model": data["model"],
            "url": data["url"],
            "api_key": data.get("api_key", "")
        }

        if existing_index != -1:
            # UPDATE existing
            configs[existing_index] = new_config
            log.info(f"Updated proxy config: {data['name']}")
        else:
            # ADD new
            configs.append(new_config)
            log.info(f"Added new proxy config: {data['name']}")

        save_proxy_configs(configs)

        return jsonify({"success": True, "config": new_config})
    except Exception as e:
        log.exception(f"Error saving proxy config: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/sync_characters', methods=['POST'])
def api_sync_characters():
    """Endpoint to manually trigger Hugging Face synchronization."""
    try:
        log.info("Manual synchronization triggered by user.")
        sync_hf_characters() # This calls your existing sync function
        return jsonify({"success": True, "message": "Synchronization complete."})
    except Exception as e:
        log.error(f"Manual sync failed: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/proxy/configs/delete', methods=['POST'])
def api_delete_proxy_config():
    """API endpoint to delete a proxy configuration by name."""
    try:
        data = request.json
        name_to_delete = data.get('name')
        if not name_to_delete:
            return jsonify({"success": False, "error": "Configuration name is required"}), 400

        configs = load_proxy_configs()
        original_count = len(configs)
        # Filter out the config to delete
        configs = [c for c in configs if c['name'].lower() != name_to_delete.lower()]

        if len(configs) == original_count:
            return jsonify({"success": False, "error": "Configuration not found"}), 404

        save_proxy_configs(configs)
        log.info(f"Deleted proxy config: {name_to_delete}")
        return jsonify({"success": True})
    except Exception as e:
        log.exception(f"Error deleting proxy config: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/user/persona', methods=['GET'])
def api_get_user_persona():
    """API endpoint to get the user's persona and avatar URL."""
    try:
        persona = load_user_persona()
        
        # Dynamic lookup: Check for gif, webp, png, etc.
        avatar_url = None
        for ext in ["gif", "webp", "png", "jpg", "jpeg"]:
            check_path = os.path.join(USER_DIR, f"avatar.{ext}")
            if os.path.exists(check_path):
                # Add timestamp to bust cache
                avatar_url = f"/{USER_DIR}/avatar.{ext}?v={int(os.path.getmtime(check_path))}"
                break
        
        persona['avatar_url'] = avatar_url
        return jsonify(persona)
    except Exception as e:
        log.exception(f"Error getting user persona: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/user/persona', methods=['POST'])
def api_save_user_persona():
    """API endpoint to save the user's persona and avatar."""
    try:
        data = request.json
        avatar_base64 = data.get("avatar_base64")

        # 1. Handle avatar upload
        if avatar_base64:
            try:
                if "," in avatar_base64:
                    header, encoded = avatar_base64.split(",", 1)
                else:
                    header = ""
                    encoded = avatar_base64

                # --- NEW: Detect Extension ---
                file_ext = "png" # Default
                if "image/gif" in header:
                    file_ext = "gif"
                elif "image/jpeg" in header:
                    file_ext = "jpg"
                elif "image/webp" in header:
                    file_ext = "webp"
                
                avatar_data = base64.b64decode(encoded)

                # Remove OLD avatars of any type to prevent conflicts
                for ext in ["png", "jpg", "jpeg", "gif", "webp"]:
                    old_path = os.path.join(USER_DIR, f"avatar.{ext}")
                    if os.path.exists(old_path):
                        os.remove(old_path)

                # Save NEW avatar
                new_filename = f"avatar.{file_ext}"
                avatar_path = os.path.join(USER_DIR, new_filename)
                
                with open(avatar_path, "wb") as f:
                    f.write(avatar_data)
                log.info(f"User avatar saved to {avatar_path}")
                
            except Exception as e:
                log.exception(f"Failed to decode or save user avatar: {e}")
                return jsonify({"success": False, "error": f"Failed to save avatar: {e}"}), 400

        # 2. Save the rest of the persona data
        persona_to_save = {
            "name": data.get("name", "User"),
            "in_chat_name": data.get("in_chat_name", "User"),
            "description": data.get("description", "")
        }
        save_user_persona(persona_to_save)

        # 3. Return data. We need to find the file we just saved (or existing one)
        new_persona = load_user_persona()
        
        # Dynamic lookup for avatar file
        avatar_url = None
        for ext in ["gif", "webp", "png", "jpg", "jpeg"]:
            check_path = os.path.join(USER_DIR, f"avatar.{ext}")
            if os.path.exists(check_path):
                avatar_url = f"/{USER_DIR}/avatar.{ext}?v={int(time.time())}"
                break

        new_persona['avatar_url'] = avatar_url
        return jsonify(new_persona)

    except Exception as e:
        log.exception(f"Error saving user persona: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route(f'/{USER_DIR}/<path:filename>')
def serve_user_file(filename):
    """Serves the user's avatar file."""
    # Security check: only allow serving known avatar filenames
    valid_filenames = ["avatar.png", "avatar.gif", "avatar.jpg", "avatar.jpeg", "avatar.webp"]
    
    if filename not in valid_filenames:
        log.warning(f"Attempted to access non-avatar user file: {filename}")
        return jsonify({"error": "Access denied"}), 403

    user_dir_abs = os.path.abspath(USER_DIR)
    try:
        return send_from_directory(user_dir_abs, filename, as_attachment=False)
    except FileNotFoundError:
        return jsonify({"error": "File not found"}), 404


@app.route('/api/character/create', methods=['POST'])
def api_create_character():
    try:
        data = request.json
        folder = data.get('folder')
        proxy_config = data.get('proxy_config')
        if not folder:
            return jsonify({"success": False, "error": "Folder name is required"}), 400

        char_dir = os.path.join(CHARACTERS_DIR, folder)
        if os.path.exists(char_dir):
            return jsonify({"success": False, "error": "Character with this folder name already exists"}), 409

        # --- Autotag Logic ---
        raw_first_mes = data.get('first_mes', '')
        # Pass proxy_config below
        tagged_first_mes = asyncio.run(autotag_greeting_emotion(raw_first_mes, proxy_config=proxy_config))

        # 1. Initialize the character data structure ONCE
        character_data = {
            "name": data.get('name', folder),
            "description": data.get('description', ''),
            "personality": data.get('personality', ''),
            "scenario": data.get('scenario', ''),
            "mes_example": data.get('mes_example', ''),
            "first_mes": tagged_first_mes, 
            "character_book": data.get('character_book', None),
            "settings": data.get('settings', {})
        }

        # Create directory
        os.makedirs(char_dir, exist_ok=True)

        # --- Handle Avatar Upload ---
        avatar_base64 = data.get('avatar_base64')
        # Use existing URL if no base64 is provided
        final_avatar_url = character_data['settings'].get('avatar', '')

        if avatar_base64:
            try:
                if "," in avatar_base64:
                    header, encoded = avatar_base64.split(",", 1)
                else:
                     encoded = avatar_base64
        
                # --- NEW LOGIC: DETECT EXTENSION ---
                # NOTE: These lines must be indented to be INSIDE the 'try' block
                file_ext = "png" # Default
                if "image/gif" in header:
                    file_ext = "gif"
                elif "image/jpeg" in header:
                    file_ext = "jpg"
                elif "image/webp" in header:
                    file_ext = "webp"
                elif "video/mp4" in header:
                    file_ext = "mp4"
                elif "video/webm" in header:
                    file_ext = "webm"
                    
                image_data = base64.b64decode(encoded)
                avatar_filename = f"avatar.{file_ext}" # Use dynamic extension
                avatar_path = os.path.join(char_dir, avatar_filename)
                
                # Remove old avatars if they exist with different extensions to avoid confusion
                for ext in ["png", "jpg", "jpeg", "gif", "webp", "mp4", "webm"]:
                    old_path = os.path.join(char_dir, f"avatar.{ext}")
                    if os.path.exists(old_path):
                        os.remove(old_path)

                with open(avatar_path, "wb") as f:
                    f.write(image_data)
                
                timestamp = int(time.time())
                final_avatar_url = f"/characters/{folder}/{avatar_filename}?v={timestamp}"
                
                log.info(f"Saved uploaded avatar ({file_ext}) for {folder}")
            except Exception as e:
                log.error(f"Failed to save avatar image: {e}")
        
        # 2. Update the settings with the final avatar URL
        # We modify the EXISTING dictionary, we do NOT create a new one.
        character_data['settings']['avatar'] = final_avatar_url

        # 3. Save Data
        save_character_data(folder, character_data)
        init_memory_db(folder)
        
        log.info(f"Created character: {folder}")
        return jsonify({"success": True, "folder": folder})
    except Exception as e:
        log.exception(f"Error creating character: {e}")
        return jsonify({"success": False, "error": str(e)}), 500
        

@app.route('/api/character/<path:folder>/edit', methods=['POST'])
def api_edit_character(folder: str):
    try:
        data = request.json
        proxy_config = data.get('proxy_config')
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        if not os.path.exists(char_dir):
            return jsonify({"success": False, "error": "Character not found"}), 404

        # Load existing data so we don't lose fields not present in the request
        character_data = load_character_data(folder)

        # --- Autotag Logic ---
        new_first_mes = data.get('first_mes')
        old_first_mes = character_data.get('first_mes', '')

        if new_first_mes is not None and new_first_mes != old_first_mes:
            log.info(f"Autotag: Greeting changed for '{folder}'. Running AI analysis.")
            # Pass proxy_config below
            tagged_first_mes = asyncio.run(autotag_greeting_emotion(new_first_mes, proxy_config=proxy_config))
            character_data['first_mes'] = tagged_first_mes
        else:
            character_data['first_mes'] = old_first_mes

        # Update fields directly into the loaded dictionary
        character_data['name'] = data.get('name', character_data.get('name', folder))
        character_data['description'] = data.get('description', character_data.get('description', ''))
        character_data['personality'] = data.get('personality', character_data.get('personality', ''))
        character_data['scenario'] = data.get('scenario', character_data.get('scenario', ''))
        character_data['mes_example'] = data.get('mes_example', character_data.get('mes_example', ''))

        
        if 'character_book' in data:
            character_data['character_book'] = data['character_book']
        
        # Merge settings (don't overwrite if keys are missing in request)
        new_settings = data.get('settings', {})
        current_settings = character_data.get('settings', {})
        current_settings.update(new_settings) # Update existing settings with new ones
        character_data['settings'] = current_settings

                # --- Handle Avatar Upload ---
        avatar_base64 = data.get('avatar_base64')
        final_avatar_url = character_data['settings'].get('avatar', '')

        if avatar_base64:
            try:
                if "," in avatar_base64:
                    header, encoded = avatar_base64.split(",", 1)
                else:
                    header = "" # Fallback
                    encoded = avatar_base64
                
                # --- DYNAMIC EXTENSION DETECTION ---
                file_ext = "png" # Default
                if "image/gif" in header:
                    file_ext = "gif"
                elif "image/jpeg" in header:
                    file_ext = "jpg"
                elif "image/webp" in header:
                    file_ext = "webp"
                elif "video/mp4" in header:
                    file_ext = "mp4"
                elif "video/webm" in header:
                    file_ext = "webm"

                image_data = base64.b64decode(encoded)
                avatar_filename = f"avatar.{file_ext}" # Use dynamic extension
                avatar_path = os.path.join(char_dir, avatar_filename)
                
                # Remove old avatars to prevent duplicates
                for ext in ["png", "jpg", "jpeg", "gif", "webp", "mp4", "webm"]:
                    old_path = os.path.join(char_dir, f"avatar.{ext}")
                    if os.path.exists(old_path):
                        os.remove(old_path)

                with open(avatar_path, "wb") as f:
                    f.write(image_data)
                
                timestamp = int(time.time())
                final_avatar_url = f"/characters/{folder}/{avatar_filename}?v={timestamp}"
                log.info(f"Updated avatar for {folder} to {avatar_filename}")
            except Exception as e:
                log.error(f"Failed to update avatar image: {e}")
        
        # Handle clearing avatar
        elif data.get('settings', {}).get('avatar') == "":
             final_avatar_url = ""

        # Set final avatar URL
        character_data['settings']['avatar'] = final_avatar_url

        save_character_data(folder, character_data)
        log.info(f"Edited character: {folder}")
        return jsonify({"success": True})
    except Exception as e:
        log.exception(f"Error editing character: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>', methods=['GET'])
def api_get_character(folder: str):
    try:
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        if not os.path.exists(char_dir):
            return jsonify({"error": "Character not found"}), 404

        character_data = load_character_data(folder)
        if not character_data:
            return jsonify({"error": "Character data file could not be read"}), 500


        # Get session_id from query params, default to None
        session_id_param = request.args.get('session_id')
        session_id = int(session_id_param) if session_id_param else None

        memories = load_all_memories(folder, session_id=session_id)
        
        # --- START NEW GREETING COUNT LOGIC ---
        greeting_total = 0
        greeting_index = 0
        
        settings = character_data.get('settings', {})
        first_greeting = character_data.get('first_mes', '')
        alt_greetings = settings.get('alternate_greetings', [])

        all_greetings = [first_greeting] + alt_greetings
        all_greetings = [g for g in all_greetings if g and g.strip()] # Filter out empty
        greeting_total = len(all_greetings)

        if greeting_total > 0:
            # Find the *first* assistant message in the database
            first_assistant_mem = next((m for m in memories if m['role'] == 'assistant'), None)
            if first_assistant_mem:
                try:
                    # Find its index in the greeting list
                    current_index = all_greetings.index(first_assistant_mem['content'])
                    greeting_index = current_index + 1
                except ValueError:
                    # The message in the DB isn't in the list (e.g., edited)
                    greeting_index = 1 # Default to 1
            else:
                # No history, so it *will be* the first one
                greeting_index = 1
        # --- END NEW GREETING COUNT LOGIC ---


        # The entire character_data object now has the new structure. We just add the folder and memories.
        response_data = {
            **character_data, # Unpack the entire character object
            "folder": folder,
            "memories": memories,
            "greeting_total": greeting_total,  # <-- ADD THIS
            "greeting_index": greeting_index   # <-- ADD THIS
        }

        return jsonify(response_data)
    except Exception as e:
        log.exception(f"Error getting character {folder}: {e}")
        return jsonify({"error": str(e)}), 500



@app.route('/api/characters', methods=['GET'])
def api_get_characters():
    try:
        characters = get_available_characters()
        result = []
        for folder in characters:
            # Load basic data
            character_data = load_character_data(folder)
            if not character_data:
                continue 

            settings = character_data.get("settings", {})
            card_name = settings.get('card_name', settings.get('display_name', character_data.get('name', folder)))
            display_name = settings.get('display_name', character_data.get('name', folder))

            # --- NEW LOGIC: Count messages in DB ---
            msg_count = 0
            try:
                db_path = get_character_memory_db(folder)
                if os.path.exists(db_path):
                    conn = sqlite3.connect(db_path)
                    cur = conn.cursor()
                    # Count only user and assistant messages (exclude system/summary)
                    cur.execute("SELECT COUNT(*) FROM memories WHERE role IN ('user', 'assistant')")
                    msg_count = cur.fetchone()[0]
                    conn.close()
            except Exception as e:
                log.error(f"Error counting messages for {folder}: {e}")
                msg_count = 0
            # ---------------------------------------

            result.append({
                "folder": folder,
                "card_name": card_name,
                "display_name": display_name,
                "settings": settings,
                "msg_count": msg_count,  # Send the count to frontend
                "has_history": msg_count > 0
            })
            
        # Sort by message count (active chats first)
        result.sort(key=lambda x: x['msg_count'], reverse=True)
        
        return jsonify({"characters": result})
    except Exception as e:
        log.exception(f"Error in /api/characters: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/character/<path:folder>/regenerate-greeting', methods=['POST'])
def api_regenerate_greeting(folder: str):
    try:
        data = request.json
        memory_id_to_replace = data.get('memory_id')
        proxy_config = data.get('proxy_config')
        
        if not memory_id_to_replace:
            return jsonify({"success": False, "error": "Memory ID is required"}), 400

        # Load character data to get all possible greetings
        character_data = load_character_data(folder)
        settings = character_data.get('settings', {})

        first_greeting = character_data.get('first_mes', '')
        alt_greetings = settings.get('alternate_greetings', [])

        # This creates the fixed, sequential list of all greetings
        all_greetings = [first_greeting] + alt_greetings
        all_greetings = [g for g in all_greetings if g and g.strip()] # Filter out empty greetings

        if not all_greetings:
             return jsonify({"success": False, "error": "No greetings available for this character."}), 404

        db_path = get_character_memory_db(folder)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # Get the text of the current greeting
        cur.execute("SELECT content, session_id FROM memories WHERE id = ?", (memory_id_to_replace,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"success": False, "error": "Original greeting not found in memory."}), 404
        current_greeting_text = row[0]
        current_session_id = row[1]

        # --- START: MODIFIED LOGIC (Sequential, not random) ---

        # 1. Check if there are multiple greetings to cycle through
        if len(all_greetings) <= 1:
            conn.close()
            return jsonify({"success": False, "error": "No alternative greetings available to switch to."}), 400

        # 2. Find the index of the current greeting in our fixed list
        try:
            current_index = all_greetings.index(current_greeting_text)
        except ValueError:
            # Fallback: If the current text isn't in the list (e.g., edited character),
            # just default to showing the first greeting in the list.
            current_index = -1 # This will become 0 in the next step

        # 3. Get the next greeting's index, looping back to the start if needed
        next_index = (current_index + 1) % len(all_greetings)
        new_greeting = all_greetings[next_index]

        # --- END: MODIFIED LOGIC ---

        # --- Database Transaction ---
        # 1. Delete the old greeting
        cur.execute("DELETE FROM memories WHERE id = ?", (memory_id_to_replace,))
        log.info(f"Regenerate: Deleted old greeting (ID: {memory_id_to_replace}) for {folder}.")

        # 2. Add the new greeting (Update Importance Calculation)
        # Pass proxy_config below
        importance = asyncio.run(calculate_importance_score(new_greeting, 'assistant', folder, proxy_config=proxy_config))
        
        # Embeddings remain using Chutes (Correct, no change needed here)
        emb = embed_text(new_greeting)
        
        cur.execute(
            "INSERT INTO memories (session_id, role, content, embedding, created_at, memory_type, importance_score, access_count, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (current_session_id, 'assistant', new_greeting, json.dumps(emb), datetime.now(timezone.utc).isoformat(), 'shortterm', importance, 0, datetime.now(timezone.utc).isoformat()),
        )
        new_memory_id = cur.lastrowid
        log.info(f"Regenerate: Inserted new greeting (ID: {new_memory_id}) for {folder}.")

        conn.commit()
        conn.close()

        

        # --- START: Find and Save Last Emotion ---
        last_emotion = "neutral"
        try:
            all_tags_found = re.findall(r'(\[\w+\])', new_greeting.lower())
            if all_tags_found:
                latest_tag = all_tags_found[-1]
                if latest_tag in tag_to_emotion_map:
                    last_emotion = tag_to_emotion_map[latest_tag]

            character_data = load_character_data(folder)
            if "settings" not in character_data: character_data["settings"] = {}
            character_data["settings"]["last_emotion"] = last_emotion
            save_character_data(folder, character_data)
            log.info(f"Saved last emotion '{last_emotion}' for {folder} after greeting regen")
        except Exception as e:
            log.warning(f"Failed to save last_emotion to file after greeting regen: {e}")
        # --- END: Find and Save Last Emotion ---

        return jsonify({
            "success": True, 
            "new_greeting": new_greeting,
            "new_memory_id": new_memory_id,
            "greeting_total": len(all_greetings),     # <-- ADD THIS
            "greeting_index": next_index + 1          # <-- ADD THIS
        })
    except Exception as e:
        log.exception(f"Error regenerating greeting for {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500



# [REPLACE your old api_character_chat function in main.py with this one]

@app.route('/api/character/<path:folder>/chat', methods=['POST'])
def api_character_chat(folder: str):
    try:
        data = request.json
        user_message = data.get('user_message', '')
        proxy_config = data.get('proxy_config')
        session_id = data.get('session_id')
        
        # If no session_id provided, find the latest one
        if not session_id:
            
            db_path = get_character_memory_db(folder)
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            
            # Check for existing session
            cur.execute("SELECT id FROM sessions ORDER BY last_active DESC LIMIT 1")
            row = cur.fetchone()
            
            if row:
                session_id = row[0]
                conn.close() # Safe to close here if we found one
            else:
                # Logic to create new session internally
                now = datetime.now(timezone.utc).isoformat()
                
                # Get count for naming
                cur.execute("SELECT COUNT(*) FROM sessions")
                count = cur.fetchone()[0]
                new_name = f"Chat {count + 1}"
    
                # Insert new session
                cur.execute("INSERT INTO sessions (name, created_at, last_active) VALUES (?, ?, ?)", (new_name, now, now))
                conn.commit()
                session_id = cur.lastrowid # Get the real ID
                conn.close() 

                
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        if not os.path.exists(char_dir):
            return jsonify({"error": "Character not found"}), 404

        # 1. LOAD DATA
        character_data = load_character_data(folder)
        user_persona = load_user_persona()

        # 2. GET NAMES
        settings = character_data.get("settings", {})
        in_chat_char_name = settings.get("display_name", character_data.get("name", folder))
        user_name = user_persona.get("in_chat_name", "User")

        # 3. LOAD AND PREPARE ALL PROMPTS
        
        

        # Load raw prompt data
        raw_description = character_data.get("description", "")        
        raw_personality = character_data.get("personality", "")
        raw_scenario = character_data.get("scenario", "")
        raw_first_message = character_data.get("first_mes", "") # <-- FIX: Load raw first message

        # NOW, replace placeholders for the AI's system prompt
        description_prompt = replace_placeholders(raw_description, in_chat_char_name, user_name)
        personality_prompt = replace_placeholders(raw_personality, in_chat_char_name, user_name)
        scenario_prompt = replace_placeholders(raw_scenario, in_chat_char_name, user_name)
        
        # Load presets and replace placeholders in them too
        presets = load_presets(PRESET_FILE, in_chat_char_name, user_name)
        system_preset = replace_placeholders(presets.get("system", ""), in_chat_char_name, user_name)
        pre_prompt_preset = replace_placeholders(presets.get("pre", ""), in_chat_char_name, user_name)

        is_first_interaction = not has_existing_memories(folder)

        # CHANGE THIS: Don't use has_existing_memories(folder)
        # Check if THIS specific session has memories
        current_session_memories = load_all_memories(folder, session_id=session_id)
        is_first_interaction = len(current_session_memories) == 0

        # Handle first greeting (non-streaming)
        if is_first_interaction and not user_message:
            log.info(f"Starting new chat for '{folder}' with first message in Session {session_id}.")
            
            # Ensure the system knows who it is talking to right away
            initial_system_block = f"You are {in_chat_char_name}. You are roleplaying with {user_name}."
            add_memory("system", initial_system_block, folder, session_id=session_id)

            if description_prompt: 
                add_memory("system", description_prompt, folder, session_id=session_id)
            # --- NEW: Load all RAW greetings to get count ---
            alt_greetings = settings.get('alternate_greetings', [])
            all_raw_greetings = [raw_first_message] + alt_greetings 
            all_raw_greetings = [g for g in all_raw_greetings if g and g.strip()]
            if not all_raw_greetings:
                all_raw_greetings = [f"Hello, I am {in_chat_char_name}."] 

            raw_initial_message = all_raw_greetings[0]
            greeting_total = len(all_raw_greetings)
            greeting_index = 1 

            # 2. Save Greeting to THIS Session ID
            initial_importance = asyncio.run(calculate_importance_score(raw_initial_message, 'assistant', folder))
            assistant_mem_id = add_memory_with_importance('assistant', raw_initial_message, folder, initial_importance, session_id=session_id)
        
            # --- END FIX ---
            
            # --- FIX: Send the PLACEHOLDER-REPLACED message to the frontend ---
            display_initial_message = replace_placeholders(raw_initial_message, in_chat_char_name, user_name)
            # --- END FIX ---

            initial_emotion = "neutral"
            try:
                tags_found = re.findall(r'(\[\w+\])', raw_initial_message.lower())
                if tags_found and tags_found[0] in tag_to_emotion_map:
                    initial_emotion = tag_to_emotion_map[tags_found[0]]
            except Exception: pass

            return jsonify({
                "assistant_reply": display_initial_message,
                "assistant_memory_id": assistant_mem_id,
                "initial_emotion": initial_emotion,
                "greeting_total": greeting_total,
                "greeting_index": greeting_index
            })
        # ... (rest of the function remains the same) ...
        # Prepare the user message
        message_text = replace_placeholders(user_message, in_chat_char_name, user_name)

        if is_first_interaction:
             # Fallback logic if user sends message first
             initial_system_block = f"You are {in_chat_char_name}. You are roleplaying with {user_name}."
             add_memory("system", initial_system_block, folder, session_id=session_id)
             if description_prompt: add_memory("system", description_prompt, folder, session_id=session_id)
             if personality_prompt: add_memory("system", personality_prompt, folder, session_id=session_id)

        # Add user message to DB
        # UPDATE: Pass proxy_config to importance calculation
        importance = asyncio.run(calculate_importance_score(message_text, 'user', folder, proxy_config=proxy_config))
        
        log.info(f"MATCH_RATING - User Message Rating: {importance}") 
        user_mem_id = add_memory('user', message_text, folder, 'shortterm', importance, session_id=session_id)
    
        
        # --- BUILD MESSAGES FOR AI ---
        messages = []
        
        # EXPLICITLY TELL THE AI WHO THE USER IS AT THE VERY TOP
        messages.append({"role": "system", "content": f"Current Date/Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}\nYou are {in_chat_char_name}. Your roleplay partner is {user_name}."})
                # --- FIX: INJECT USER PERSONA DESCRIPTION ---
        user_desc = user_persona.get("description", "")
        if user_desc:
            messages.append({"role": "system", "content": f"[{user_name}'s Persona/Description]:\n{user_desc}"})
        # --------------------------------------------
        

        if system_preset:
            messages.append({"role": "system", "content": system_preset})
        if description_prompt:
             messages.append({"role": "system", "content": description_prompt})
        if personality_prompt: 
            messages.append({"role": "system", "content": personality_prompt})
        if scenario_prompt:
             messages.append({"role": "system", "content": f"Scenario:\n{scenario_prompt}"})
        if pre_prompt_preset:
            messages.append({"role": "system", "content": pre_prompt_preset})


        all_mems = load_all_memories(folder, session_id=session_id) # <-- Pass session_id
        
        # ... (Logic to detect First Interaction) ...
        is_first_interaction = len([m for m in all_mems if m['role'] in ('user', 'assistant')]) == 0
        
        conversation_history = [m for m in all_mems if m['role'] in ('user', 'assistant') and m['id'] <= user_mem_id]
        
        # Retrieve and add context memories
        retrieved = retrieve_comprehensive_memory(message_text, folder, session_id, RETRIEVE_K)

        if retrieved:
            # Batch update the access counts in a single transaction
            retrieved_ids = [m['id'] for m in retrieved]
            batch_update_memory_access(retrieved_ids, folder) # <-- Colon is REMOVED

            # Now build the context
            memory_context = build_optimized_context(retrieved, message_text, folder)
            # Insert context after system prompts but before history
            messages.insert(3 if personality_prompt else 2, {"role": "system", "content": f"Important memories and context:\n{memory_context}"})
            

        # =================================================================
        # NEW: LOREBOOK INJECTION
        # =================================================================
        char_book = character_data.get('character_book')
        if char_book:
            # 1. Get Scan Depth (How many previous messages to look at?)
            scan_depth = char_book.get('scan_depth', 2)
            
            # 2. Build the text to scan
            # Start with the current user message
            text_to_scan = message_text 
            
            # Add the last N messages from history
            # (conversation_history is already loaded in your existing code)
            recent_history = conversation_history[-scan_depth:] 
            for h in recent_history:
                text_to_scan += " " + h['content']

            # 3. Process
            lore_content = process_character_book(char_book, text_to_scan)
            
            # 4. Inject into prompts if triggered
            if lore_content:
                # We insert it as a system message. 
                # You can prepend "World Info:" or "Lorebook:" to help the AI understand.
                messages.insert(-1, {"role": "system", "content": f"[World Info / Lorebook]:\n{lore_content}"})
        # =================================================================
        
        # Add recent history
        for mem in conversation_history[-50:]:

             messages.append({"role": mem['role'], "content": mem['content']})

        # The user message is already in history, so we don't add it again here.

        # Generator function for streaming
        def generate_response():
            # Get the event loop managed by nest_asyncio
            loop = asyncio.get_event_loop()
            full_reply = ""
            assistant_mem_id = None # Initialize assistant_mem_id

            # --- START OF FIX ---
            # 1. Define state variables in the outer function's scope
            last_emotion_streamed = "neutral"
            has_sent_emotion_event = False
            # --- END OF FIX ---

            try:
                # 1. Send metadata first
                metadata = {"type": "metadata", "user_memory_id": user_mem_id}
                yield f"data: {json.dumps(metadata)}\n\n"

                # Determine which stream function to call
                stream_iterator = None
                if proxy_config and proxy_config.get('url'):
                    log.info(f"Routing chat request through proxy stream: {proxy_config.get('name')}")
                    stream_iterator = call_proxy_stream(messages, proxy_config)
                else:
                    log.info("Routing chat request through default Chutes API stream.")
                    stream_iterator = call_chutes_stream(messages)

                # 2. Define the async generator that processes the stream
                async def stream_processor():
                    nonlocal full_reply
                    # --- START OF FIX ---
                    # 2. Use 'nonlocal' to modify the outer scope variables
                    nonlocal last_emotion_streamed
                    nonlocal has_sent_emotion_event
                    # --- END OF FIX ---

                    async for chunk in stream_iterator:
                        if not chunk: continue
                        
                        log.info(f"Raw Stream Chunk: {chunk}") # <-- ADD THIS LINE

                        full_reply += chunk
                        chunk_data = {"type": "chunk", "text": chunk}
                        yield f"data: {json.dumps(chunk_data)}\n\n" # Send text chunk immediately

                        # --- START: REVISED EMOTION LOGIC ---
                        current_emotion = "neutral" # Default for this check
                        all_tags_found = re.findall(r'(\[\w+\])', full_reply.lower())
                        if all_tags_found:
                            latest_tag = all_tags_found[-1]
                            if latest_tag in tag_to_emotion_map:
                                current_emotion = tag_to_emotion_map[latest_tag]

                        # Check if this is a NEW emotion
                        if current_emotion != last_emotion_streamed: # <-- Use outer var
                            last_emotion_streamed = current_emotion # <-- Update outer var
                            log.info(f"Streaming emotion detected: {current_emotion}")
                            expression_data = {"type": "expression", "emotion": current_emotion}
                            yield f"data: {json.dumps(expression_data)}\n\n"
                            has_sent_emotion_event = True # <-- Update outer var
                        # --- END: REVISED EMOTION LOGIC ---

                # 3. *** THIS IS THE FIX ***
                # Create the async generator
                processor = stream_processor()

                # Consume the generator fully using the event loop
                # We need to yield its results back to the Flask response
                try:
                    while True:
                        # Get the next item from the processor
                        chunk_to_yield = loop.run_until_complete(processor.__anext__())
                        # Yield it to the client
                        yield chunk_to_yield
                except StopAsyncIteration:
                    # --- START OF FIX ---
                    # 3. Check the variables from the outer scope. The .gi_frame access is GONE.
                    if not has_sent_emotion_event and last_emotion_streamed == "neutral":
                        log.info("No tags found in message. Sending final 'neutral' expression event.")
                        expression_data = {"type": "expression", "emotion": "neutral"}
                        yield f"data: {json.dumps(expression_data)}\n\n"
                    # --- END OF FIX ---

                    # The stream is finished, `full_reply` is now populated
                    log.info("Stream processing complete.")
                    pass

                # 4. ***NOW `full_reply` IS POPULATED***
                # Do all the post-processing

                # --- START OF FIX ---
                # 4. Rename this variable to avoid confusion with the streaming one
                last_emotion_to_save = "neutral"
                try:
                    all_tags_found = re.findall(r'(\[\w+\])', full_reply.lower())
                    if all_tags_found:
                        latest_tag = all_tags_found[-1]
                        if latest_tag in tag_to_emotion_map:
                            last_emotion_to_save = tag_to_emotion_map[latest_tag] # <-- Use new var name
                except Exception as e:
                    log.warning(f"Error parsing last emotion from full_reply: {e}")
                # --- END OF FIX ---

                                # ... (inside api_character_chat -> generate_response -> except StopAsyncIteration:)

                # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                # !!!!! THIS IS THE LINE YOU NEEDED TO FIX !!!!!
                # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                reply_with_names = replace_placeholders(full_reply, in_chat_char_name, user_name)
                
                # --- START OF FIX ---
                # Create a clean version of the reply for the database
                clean_reply_for_db = strip_think_tags(reply_with_names)

                # UPDATE: Pass proxy_config to importance calculation for AI reply
                reply_importance = loop.run_until_complete(calculate_importance_score(clean_reply_for_db, 'assistant', folder, proxy_config=proxy_config))
                
                log.info(f"MATCH_RATING - Assistant Reply Rating: {reply_importance}")
                assistant_mem_id = add_memory_with_importance('assistant', clean_reply_for_db, folder, reply_importance, session_id=session_id)
                

                # --- START: Save last emotion to file ---


                # --- START: Save last emotion to file ---
                try:
                    character_data = load_character_data(folder)
                    if "settings" not in character_data: character_data["settings"] = {}
                    character_data["settings"]["last_emotion"] = last_emotion_to_save # <-- Use new var name
                    save_character_data(folder, character_data)
                    log.info(f"Saved last emotion '{last_emotion_to_save}' for {folder}")
                except Exception as e:
                    log.warning(f"Failed to save last_emotion to file: {e}")
                # --- END: Save last emotion to file ---

                # 5. Send final metadata including the new ID
                final_data = {"type": "final", "assistant_memory_id": assistant_mem_id}

                yield f"data: {json.dumps(final_data)}\n\n"

                # 6. Run memory cleanup using the same loop
                current_history_len = len([m for m in load_all_memories(folder, session_id=session_id) if m['role'] in ('user', 'assistant')])
                
                if current_history_len > 0 and current_history_len % MEMORY_CLEANUP_INTERVAL == 0:
                     loop.run_until_complete(advanced_memory_management(folder, session_id=session_id, proxy_config=proxy_config))
                
                loop.run_until_complete(prune_and_summarize(folder, target_session_id=session_id, proxy_config=proxy_config))

            except Exception as e:
                log.exception(f"Error during stream generation: {e}")
                error_data = {"type": "error", "text": f"Stream generation failed: {e}"}
                yield f"data: {json.dumps(error_data)}\n\n"




        # Return the generator as a streaming response
        return Response(generate_response(), mimetype='text/event-stream')

    except Exception as e:
        log.exception(f"Error setting up chat stream for {folder}: {e}")
        # Return a non-streaming error response if setup fails
        return jsonify({"error": f"Failed to initiate chat stream: {e}"}), 500

@app.route('/api/character/<path:folder>/memory/delete', methods=['POST'])
def api_delete_memory(folder: str):
    try:
        data = request.json
        start_memory_id = data.get('id')
        if not start_memory_id:
            return jsonify({"success": False, "error": "Starting memory ID is required"}), 400

        db_path = get_character_memory_db(folder)
        if not os.path.exists(db_path):
            return jsonify({"success": False, "error": "Character database not found"}), 404

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # Step 1: Get the timestamp of the message to start deleting from.
        cur.execute("SELECT created_at, session_id FROM memories WHERE id = ?", (start_memory_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            log.warning(f"Attempted to delete from non-existent memory ID {start_memory_id} for character: {folder}")
            return jsonify({"success": False, "error": "Starting memory ID not found"}), 404
        start_timestamp = row[0]
        current_session_id = row[1]

        # Step 2 (Optional but good for logging): Get the count of messages to be deleted.
        # FIX: Changed DELETE to SELECT COUNT(*) so fetchone() gets a result
        cur.execute("SELECT COUNT(*) FROM memories WHERE session_id = ? AND created_at >= ?", (current_session_id, start_timestamp))
        delete_count = cur.fetchone()[0]

        # Step 3: Delete the target message and all subsequent messages WITHIN THE SAME SESSION.
        cur.execute("DELETE FROM memories WHERE session_id = ? AND created_at >= ?", (current_session_id, start_timestamp))
        conn.commit()
        conn.close()

        log.info(f"Cascading delete for '{folder}': Deleted {delete_count} memories starting from ID {start_memory_id}.")
        return jsonify({"success": True, "deleted_count": delete_count})

    except Exception as e:
        log.exception(f"Error during cascading delete for character {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>/regenerate-reply', methods=['POST'])
def api_regenerate_reply(folder: str):
    try:
        data = request.json
        unwanted_memory_id = data.get('memory_id')
        proxy_config = data.get('proxy_config') # Get proxy config from frontend

        if not unwanted_memory_id:
            return jsonify({"success": False, "error": "Memory ID is required"}), 400

        db_path = get_character_memory_db(folder)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # 1. Get the timestamp AND session_id of the unwanted AI reply
        cur.execute("SELECT created_at, session_id FROM memories WHERE id = ?", (unwanted_memory_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"success": False, "error": "Unwanted reply not found in memory."}), 404
        unwanted_timestamp = row[0]
        session_id = row[1] # <--- We have the session ID here

        # 2. Find the user's message that came *just before* it IN THIS SESSION
        cur.execute(
            "SELECT id, content FROM memories WHERE session_id = ? AND role = 'user' AND created_at < ? ORDER BY created_at DESC LIMIT 1",
            (session_id, unwanted_timestamp,)
        )
        user_message_row = cur.fetchone()
        if not user_message_row:
            conn.close()
            return jsonify({"success": False, "error": "Could not find the preceding user message to regenerate from."}), 404

        user_message_id = user_message_row[0]
        user_message_content = user_message_row[1]

        # 3. Delete the unwanted AI reply from the database
        cur.execute("DELETE FROM memories WHERE id = ?", (unwanted_memory_id,))
        conn.commit()
        log.info(f"Regenerate: Deleted unwanted reply (ID: {unwanted_memory_id}) for {folder}.")

        # 4. Now, re-run the chat logic using that user message

        character_data = load_character_data(folder)
        settings = character_data.get("settings", {})
        in_chat_name = settings.get("display_name", character_data.get("name", folder))
        description_prompt = character_data.get("description", "")
        personality_prompt = character_data.get("personality", "")

    
        user_persona = load_user_persona()
        user_name = user_persona.get("in_chat_name", "User")
        user_desc = user_persona.get("description", "")

        messages = [
            {"role": "system", "content": description_prompt},
        ]
        
        if user_desc:
             messages.append({"role": "system", "content": f"[{user_name}'s Persona/Description]:\n{user_desc}"})
        # -------------------------------

        if personality_prompt:
            messages.append({"role": "system", "content": personality_prompt})

        messages.append({"role": "system", "content": load_presets(PRESET_FILE, in_chat_name).get("pre", "")})

        # Get conversation history *before* the user's message
        cur.execute(
            "SELECT role, content FROM memories WHERE session_id = ? AND role IN ('user', 'assistant') AND created_at < ? ORDER BY created_at ASC LIMIT 10",
            (session_id, unwanted_timestamp,) # Use session_id and timestamp
        )
        history_rows = cur.fetchall()
        for row in history_rows:
            messages.append({"role": row[0], "content": row[1]})

        # --- FIX IS HERE ---
        # Pass session_id as the 3rd argument
        retrieved = retrieve_comprehensive_memory(user_message_content, folder, session_id, RETRIEVE_K)
        # -------------------
        
        if retrieved:
            memory_context = build_optimized_context(retrieved, user_message_content, folder)
            # Insert memories before the user message but after system prompts
            mem_insert_pos = len(messages) - len(history_rows)
            messages.insert(mem_insert_pos, {"role": "system", "content": f"Important memories and context:\n{memory_context}"})

        # --- NEW: LOREBOOK INJECTION FOR REGENERATE ---
        char_book = character_data.get('character_book')
        if char_book:
            scan_depth = char_book.get('scan_depth', 2)
            text_to_scan = user_message_content
            
            # We need to grab history from the DB for scanning
            # We already have `history_rows` which contains tuples of (role, content)
            # Scan the last N rows
            recent_history_rows = history_rows[-scan_depth:]
            for r in recent_history_rows:
                text_to_scan += " " + r[1] # r[1] is content

            lore_content = process_character_book(char_book, text_to_scan)
            
            if lore_content:
                # Insert before the final user message
                messages.append({"role": "system", "content": f"[World Info / Lorebook]:\n{lore_content}"})
        # ----------------------------------------------
        messages.append({"role": "user", "content": user_message_content})

        # 5. Call the API (Unified function handles both)
        log.info(f"Generating reply (Proxy: {proxy_config.get('name') if proxy_config else 'None'})...")
        reply = asyncio.run(call_chutes(messages, proxy_config=proxy_config))

        
        # 6. Add the new AI reply to the database
        user_persona = load_user_persona()
        user_name = user_persona.get("in_chat_name", "User")
        
        reply_with_names = replace_placeholders(reply, in_chat_name, user_name)
        clean_reply_for_db = strip_think_tags(reply_with_names)

        # Use the clean reply for importance scoring
        reply_importance = asyncio.run(calculate_importance_score(clean_reply_for_db, 'assistant', folder))
        # --- NEW LOGGING LINE ---
        log.info(f"MATCH_RATING - Regenerated Reply Rating: {reply_importance}")
        # ------------------------

        # Use a new timestamp for the new message
        new_timestamp = datetime.now(timezone.utc).isoformat()

        cur.execute(
            "INSERT INTO memories (session_id, role, content, embedding, created_at, memory_type, importance_score, access_count, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            # Ensure session_id is passed here too
            (session_id, 'assistant', clean_reply_for_db, json.dumps(embed_text(clean_reply_for_db)), new_timestamp, 'shortterm', reply_importance, 0, new_timestamp),
        )
        new_assistant_memory_id = cur.lastrowid
        conn.commit()
        conn.close()

        # Save last emotion logic...
        last_emotion = "neutral"
        try:
            all_tags_found = re.findall(r'(\[\w+\])', reply.lower())
            if all_tags_found:
                latest_tag = all_tags_found[-1]
                if latest_tag in tag_to_emotion_map:
                    last_emotion = tag_to_emotion_map[latest_tag]

            character_data = load_character_data(folder)
            if "settings" not in character_data: character_data["settings"] = {}
            character_data["settings"]["last_emotion"] = last_emotion
            save_character_data(folder, character_data)
            log.info(f"Saved last emotion '{last_emotion}' for {folder} after reply regen")
        except Exception as e:
            log.warning(f"Failed to save last_emotion to file after reply regen: {e}")

        log.info(f"Regenerate: Inserted new reply (ID: {new_assistant_memory_id}) for {folder}.")

        return jsonify({
            "success": True, 
            "new_assistant_reply": reply, 
            "new_assistant_memory_id": new_assistant_memory_id
        })

    except Exception as e:
        log.exception(f"Error regenerating reply for {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>/memory/edit', methods=['POST'])
def api_edit_memory(folder: str):
    try:
        data = request.json
        memory_id = data.get('memory_id')
        new_content = data.get('new_content')

        if not memory_id or new_content is None: # Allow empty string
            return jsonify({"success": False, "error": "memory_id and new_content are required"}), 400

        db_path = get_character_memory_db(folder)
        if not os.path.exists(db_path):
            return jsonify({"success": False, "error": "Character database not found"}), 404

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # Step 1: Check if the memory exists
        cur.execute("SELECT role FROM memories WHERE id = ?", (memory_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"success": False, "error": "Memory ID not found"}), 404

        role = row[0] # Get the role ('user' or 'assistant')

        # Step 2: Re-calculate the embedding for the new content
        # We must do this so that semantic search still works
        new_embedding_list = []
        if role in ('user', 'assistant', 'summary'):
            try:
                new_embedding_list = embed_text(new_content)
            except Exception as e:
                log.warning(f"Embedding failed during edit for mem_id {memory_id}: {e}")
                # We can proceed without an embedding, but it's not ideal
                new_embedding_list = []

        new_embedding_json = json.dumps(new_embedding_list)

        # Step 3: Update the memory in the database
        cur.execute(
            "UPDATE memories SET content = ?, embedding = ? WHERE id = ?",
            (new_content, new_embedding_json, memory_id)
        )
        conn.commit()
        conn.close()

        log.info(f"Edited memory {memory_id} for character: {folder}")
        return jsonify({"success": True, "new_content": new_content})

    except Exception as e:
        log.exception(f"Error during memory edit for character {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>/tts', methods=['POST'])
def api_character_tts(folder: str):
    global gemini_client
    if not gemini_client:
        gemini_client = get_gemini_client()
        if not gemini_client:
            log.error("TTS Endpoint: Gemini client is not configured.")
            return jsonify({"error": "TTS service is not configured on the server."}), 503

    try:
        data = request.json
        raw_text = data.get('text')
        memory_id = data.get('memoryId')

        if not raw_text:
            return jsonify({"error": "No text provided"}), 400
        if not memory_id:
            return jsonify({"error": "No memoryId provided"}), 400

        # Load names just for placeholder replacement
        character_data = load_character_data(folder)
        user_persona = load_user_persona()
        settings = character_data.get("settings", {})
        char_name = settings.get("display_name", character_data.get("name", "Character"))
        user_name = user_persona.get("in_chat_name", "User")

        # 1. Parse text (Now uses "Narrator" and "Character" labels)
        formatted_script = parse_to_multispeaker_script(raw_text, char_name, user_name)
        
        # 2. Strict Prompt to force Gemini to respect the labels
        final_prompt = f"""You are a script converter.
Strictly convert the following text into audio segments.
The 'Narrator' reads the descriptive text (actions).
The 'Character' speaks the dialogue lines with emotion.
Do not change the text. Do not add intro/outro.
Input Script:
{formatted_script}"""


        log.info(f"TTS: Sending Prompt:\n{final_prompt}")

        # 3. Prepare File Paths
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        file_name = f"{memory_id}.wav"
        file_path = os.path.join(char_dir, file_name)
        file_url = f"characters/{folder}/{file_name}"

        # 4. Check Cache
        if os.path.exists(file_path):
            return jsonify({"success": True, "audio_url": file_url})

        # 5. Call Gemini
        # We strictly map "Narrator" -> Kore and "Character" -> Puck
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=final_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=[
                            types.SpeakerVoiceConfig(
                                speaker='Narrator',
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                        voice_name='Kore', 
                                    )
                                )
                            ),
                            types.SpeakerVoiceConfig(
                                speaker='Character', 
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                        voice_name='Puck', 
                                    )
                                )
                            ),
                        ]
                    )
                ),
            )
        )

        audio_data = response.candidates[0].content.parts[0].inline_data.data
        wave_file(file_path, audio_data)
        log.info(f"TTS: Saved new audio file to {file_path}")

        return jsonify({"success": True, "audio_url": file_url})

    except Exception as e:
        log.exception(f"Error in TTS for {folder}: {e}")
        if "api_key" in str(e).lower():
            gemini_client = None
        return jsonify({"error": str(e)}), 500


@app.route('/characters/<path:folder>/<string:filename>')
def serve_character_file(folder: str, filename: str):
    """
    Safely serves files (audio OR images) from a specific character's directory.
    """
    # Allow specific extensions
    allowed_extensions = ('.wav', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.mp4', '.webm')
    
    if not filename.lower().endswith(allowed_extensions):
        log.warning(f"Attempted to access unauthorized file type: {filename}")
        return jsonify({"error": "Access denied"}), 403

    try:
        char_dir = os.path.abspath(os.path.join(CHARACTERS_DIR, folder))
        base_dir = os.path.abspath(CHARACTERS_DIR)

        # Prevent path traversal
        if not char_dir.startswith(base_dir):
            return jsonify({"error": "Invalid path"}), 403

        return send_from_directory(char_dir, filename, as_attachment=False)
    except Exception as e:
        log.exception(f"Could not serve file {filename} for {folder}: {e}")
        return jsonify({"error": "File not found"}), 404
        

@app.route('/api/import/character-card', methods=['POST'])
def api_import_character_card():
    """
    Receives an image/JSON file, extracts metadata (including expressions), 
    and returns the JSON so the frontend can autofill the form.
    """
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400

    try:
        # 1. Determine file type
        filename = file.filename.lower()
        card_data = None
        avatar_base64 = None

        if filename.endswith('.json'):
            # Parse JSON directly
            file_content = file.read().decode('utf-8')
            json_content = json.loads(file_content)
            
            # Handle V2 wrapper if present
            if 'spec' in json_content and 'data' in json_content:
                card_data = json_content['data']
            else:
                card_data = json_content
                
            # No image in JSON usually, so avatar_base64 stays None (frontend handles URL)
            
        else:
            # Parse Image (PNG/WebP)
            card_data = extract_card_metadata(file)
            
            # Convert image to Base64 for preview
            file.seek(0)
            image_bytes = file.read()
            mime_type = "image/png" 
            if filename.endswith('.webp'):
                mime_type = "image/webp"
            
            b64_img = base64.b64encode(image_bytes).decode('utf-8')
            avatar_base64 = f"data:{mime_type};base64,{b64_img}"

        if card_data:
            # Map standard Tavern/Chub fields
            mapped_data = {
                "name": card_data.get("name", ""),
                "description": card_data.get("description", ""),
                "personality": card_data.get("personality", ""),
                "scenario": card_data.get("scenario", ""),
                "first_mes": card_data.get("first_mes", ""),
                "mes_example": card_data.get("mes_example", ""),
                "creator_notes": card_data.get("creator_notes", ""),
                "tags": card_data.get("tags", []),
                "alternate_greetings": card_data.get("alternate_greetings", []),
                # --- NEW: Extract expressions ---
                "expressions": extract_expressions_from_json(card_data) 
            }
            
            return jsonify({
                "success": True, 
                "found_metadata": True,
                "character_data": mapped_data,
                "avatar_base64": avatar_base64
            })
        else:
            return jsonify({
                "success": True, 
                "found_metadata": False,
                "avatar_base64": avatar_base64
            })

    except Exception as e:
        log.error(f"Import failed: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>/clear', methods=['POST'])
def api_clear_character(folder: str):
    try:
        data = request.json or {}
        session_id = data.get('session_id')

        db_path = get_character_memory_db(folder)
        if not os.path.exists(db_path):
            return jsonify({"success": False, "error": "Character database not found"}), 404

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        # Logic: If session_id is provided, clear ONLY that session.
        # If NO session_id is provided (fallback), find the latest active session and clear that.
        if not session_id:
            cur.execute("SELECT id FROM sessions ORDER BY last_active DESC LIMIT 1")
            row = cur.fetchone()
            if row:
                session_id = row[0]
            else:
                conn.close()
                return jsonify({"success": False, "error": "No active session found to clear."}), 404

        # 1. Delete all memories for this specific session
        cur.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        
        # 2. We do NOT delete the session row from the 'sessions' table, 
        # because the user stays in this chat, it just becomes empty.
        
        conn.commit()
        conn.close()

        log.info(f"Cleared memories for character: {folder}, Session: {session_id}")
        return jsonify({"success": True})
    except Exception as e:
        log.exception(f"Error clearing character {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500



# NEW: delete a character (place near other /api/character routes)
@app.route('/api/character/<path:folder>/delete', methods=['POST'])
def api_delete_character(folder: str):
    try:
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        base = os.path.abspath(CHARACTERS_DIR)
        target = os.path.abspath(char_dir)
        # Prevent path traversal outside the characters directory
        if not (target == base or target.startswith(base + os.sep)):
            return jsonify({"success": False, "error": "Invalid character path"}), 400
        if not os.path.exists(char_dir):
            return jsonify({"success": False, "error": "Character not found"}), 404
        shutil.rmtree(char_dir)
        log.info(f"Deleted character: {folder}")
        return jsonify({"success": True})
    except Exception as e:
        log.exception(f"Error deleting character {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


# --- HELPER FUNCTIONS FOR EXPRESSION NESTING ---
def extract_expressions_from_json(char_data: dict) -> dict:
    """Navigates the V2 nested structure to find expressions."""
    try:
        # Check standard Chub V2 path: extensions -> chub -> expressions -> expressions
        return char_data.get('extensions', {}).get('chub', {}).get('expressions', {}).get('expressions', {})
    except AttributeError:
        return {}

def inject_expressions_into_json(char_data: dict, expressions: dict) -> dict:
    """Injects expressions into the V2 nested structure."""
    if 'extensions' not in char_data:
        char_data['extensions'] = {}
    if 'chub' not in char_data['extensions']:
        char_data['extensions']['chub'] = {}
    if 'expressions' not in char_data['extensions']['chub']:
        char_data['extensions']['chub']['expressions'] = {
            "version": "default",
            "is_default": True
        }
    
    # Save the actual image map
    char_data['extensions']['chub']['expressions']['expressions'] = expressions
    return char_data

@app.route('/api/character/<path:folder>/expressions', methods=['GET'])
def api_get_character_expressions(folder: str):
    """
    API endpoint to get expressions from the MAIN character JSON file.
    """
    try:
        # 1. Load the main character JSON
        char_data = load_character_data(folder)
        
        # 2. Extract expressions from the nested structure
        expressions = extract_expressions_from_json(char_data)

        if not expressions:
            # Fallback: Check for legacy expressions.json for backward compatibility
            legacy_path = os.path.join(CHARACTERS_DIR, folder, "expressions.json")
            if os.path.exists(legacy_path):
                try:
                    with open(legacy_path, "r", encoding="utf-8") as f:
                        expressions = json.load(f)
                    # Optional: Auto-migrate to main JSON? For now, just return it.
                except:
                    pass

        if not expressions:
            return jsonify({"success": False, "error": "No custom expressions found."})

        return jsonify({"success": True, "expressions": expressions})

    except Exception as e:
        log.exception(f"Error getting expressions for {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/character/<path:folder>/expressions', methods=['POST'])
def api_save_character_expressions(folder: str):
    """
    API endpoint to save expressions INTO the main character JSON file.
    """
    try:
        data = request.json
        if not data or 'expressions' not in data:
            return jsonify({"success": False, "error": "Invalid data. 'expressions' key is required."}), 400

        new_expressions = data['expressions']

        # 1. Load the main character JSON
        char_data = load_character_data(folder)
        
        # 2. Inject the new expressions
        char_data = inject_expressions_into_json(char_data, new_expressions)
        
        # 3. Save the main character JSON back to disk
        save_character_data(folder, char_data)

        # 4. Cleanup: Remove legacy expressions.json if it exists to avoid confusion
        legacy_path = os.path.join(CHARACTERS_DIR, folder, "expressions.json")
        if os.path.exists(legacy_path):
            os.remove(legacy_path)

        log.info(f"Saved custom expressions into main JSON for {folder}")
        return jsonify({"success": True})

    except Exception as e:
        log.exception(f"Error saving expressions for {folder}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/character/<path:folder>/impersonate', methods=['POST'])
def api_character_impersonate(folder: str):
    try:
        char_dir = os.path.join(CHARACTERS_DIR, folder)
        if not os.path.exists(char_dir):
            return jsonify({"error": "Character not found"}), 404

        # 1. Load character data to get their name
        character_data = load_character_data(folder)
        settings = character_data.get("settings", {})
        in_chat_name = settings.get("display_name", character_data.get("name", folder))

        # --- THIS IS THE NEW BLOCK ---
        # 1.5. Load user data to get their name
        user_persona = load_user_persona()
        user_in_chat_name = user_persona.get("in_chat_name", "User") # Default to "User"
        # --- END OF NEW BLOCK ---
        data = request.get_json() if request.is_json else {} # Handle optional json
        session_id = data.get('session_id') # You'll need to update frontend to send this
        # 2. Load all memories to find user's writing style
        all_mems = load_all_memories(folder, session_id=session_id)
        conversation_history = [m for m in all_mems if m['role'] in ('user', 'assistant')]
        user_history = [m for m in conversation_history if m['role'] == 'user']

        # 3. Create the appropriate system prompt
        system_prompt = ""
        if len(user_history) > 5:
            # History exists: instruct AI to mimic
            # --- "ghou" is REPLACED with user_in_chat_name ---
            system_prompt = f"""You are '{user_in_chat_name}', and you are talking to '{in_chat_name}'.
Analyze the provided chat history, paying close attention to '{user_in_chat_name}'s' writing style, tone, typical responses, and personality.
Based on the *last* message from '{in_chat_name}', write '{user_in_chat_name}'s' next reply, perfectly mimicking their established pattern.
Respond ONLY with the reply for '{user_in_chat_name}'. Do not add any other text. Use * * to show inner thoughts or actions.
Use " " to show spoken dialogue."""
        else:
            # Not enough history: instruct AI to generate a normal reply
            # --- "ghou" is REPLACED with user_in_chat_name ---
            system_prompt = f"""You are '{user_in_chat_name}', and you are talking to '{in_chat_name}'.
Based on the last message in the conversation, write a natural, in-character reply for '{user_in_chat_name}'.
Respond ONLY with the reply for '{user_in_chat_name}'. Do not add any other text. Use * * to show inner thoughts or actions.
Use " " to show spoken dialogue."""

        # 4. Build the message list for the AI
        messages = [{"role": "system", "content": system_prompt}]

        # Add the last 50 messages from history
        for mem in conversation_history[-50:]:
             messages.append({"role": mem['role'], "content": mem['content']})

        # 5. Define the streaming generator
        def generate_impersonation():
            loop = asyncio.get_event_loop()
            try:
                # Get the async generator
                # --- THIS IS THE FIX ---
                log.info("Starting impersonation stream with Chutes API...") # <-- MODIFIED LINE
                stream_iterator = call_chutes_stream(messages)                # <-- MODIFIED LINE

                # Create the async processor
                processor = stream_iterator

                # Consume the generator and yield chunks to the client
                try:
                    while True:
                        chunk_to_yield = loop.run_until_complete(processor.__anext__())
                        chunk_data = {"type": "chunk", "text": chunk_to_yield}
                        yield f"data: {json.dumps(chunk_data)}\n\n"
                except StopAsyncIteration:
                    # --- THIS IS THE OTHER FIX ---
                    log.info("Chutes impersonation stream complete.") # <-- MODIFIED LINE
                    pass

            except Exception as e:
                log.exception(f"Error during impersonation stream: {e}")
                error_data = {"type": "error", "text": f"Stream generation failed: {e}"}
                yield f"data: {json.dumps(error_data)}\n\n"

        # Return the generator as a streaming response
        return Response(generate_impersonation(), mimetype='text/event-stream')

    except Exception as e:
        log.exception(f"Error setting up impersonation stream for {folder}: {e}")
        return jsonify({"error": f"Failed to initiate impersonation stream: {e}"}), 500


@app.route('/api/user/generation_settings', methods=['GET'])
def api_get_generation_settings():
    """API endpoint to get the user's saved generation settings."""
    try:
        settings = load_generation_settings()
        return jsonify({"success": True, "settings": settings})
    except Exception as e:
        log.exception(f"Error getting generation settings: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/user/generation_settings', methods=['POST'])
def api_save_generation_settings():
    """API endpoint to save the user's generation settings."""
    try:
        data = request.json
        if not data:
            return jsonify({"success": False, "error": "No settings data provided"}), 400

        # Basic validation and type conversion
        settings_to_save = {
            "temperature": float(data.get("temp", 0.7)),
            "max_tokens": int(data.get("tokens", 0)),
            "top_k": int(data.get("top_k", 40)),
            "top_p": float(data.get("top_p", 0.9)),
            "repetition_penalty": float(data.get("rep_penalty", 1.1)),
            "frequency_penalty": float(data.get("freq_penalty", 0.3))
        }
        
        save_generation_settings(settings_to_save)
        log.info(f"Saved new generation settings: {settings_to_save}")
        return jsonify({"success": True, "settings": settings_to_save})
        
    except (ValueError, TypeError) as e:
        log.warning(f"Invalid data type provided for generation settings: {e}")
        return jsonify({"success": False, "error": f"Invalid data type: {e}"}), 400
    except Exception as e:
        log.exception(f"Error saving generation settings: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/character/<path:folder>/sessions', methods=['GET'])
def api_get_sessions(folder: str):
    try:
        
        db_path = get_character_memory_db(folder)
        if not os.path.exists(db_path):
            init_memory_db(folder)
            
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        
        # Get all sessions ordered by last active
        cur.execute("SELECT id, name, created_at, last_active FROM sessions ORDER BY last_active DESC")
        rows = cur.fetchall()
        
        sessions = []
        for r in rows:
            # Get message count for each session
            cur.execute("SELECT COUNT(*) FROM memories WHERE session_id = ? AND role IN ('user', 'assistant')", (r[0],))
            msg_count = cur.fetchone()[0]
            
            # FIXED: The append block is now indented to run only if msg_count > 0
            if msg_count > 0:
                sessions.append({  
                    "id": r[0],
                    "name": r[1],
                    "created_at": r[2],
                    "last_active": r[3],
                    "msg_count": msg_count
                })
            
        # If no sessions exist, create default
        if not sessions:
            now = datetime.now(timezone.utc).isoformat()
            cur.execute("INSERT INTO sessions (name, created_at, last_active) VALUES (?, ?, ?)", ("Chat 1", now, now))
            new_id = cur.lastrowid
            conn.commit()
            sessions.append({"id": new_id, "name": "Chat 1", "created_at": now, "last_active": now, "msg_count": 0})
            
        conn.close()
        return jsonify({"success": True, "sessions": sessions})
    except Exception as e:
        log.exception(f"Error getting sessions: {e}")
        return jsonify({"success": False, "error": str(e)}), 500
        
        
@app.route('/api/character/<path:folder>/session/create', methods=['POST'])
def api_create_session(folder: str):
    try:
        
        db_path = get_character_memory_db(folder)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        
        # Count existing sessions to name the new one
        cur.execute("SELECT COUNT(*) FROM sessions")
        count = cur.fetchone()[0]
        new_name = f"Chat {count + 1}"
        now = datetime.now(timezone.utc).isoformat()
        
        cur.execute("INSERT INTO sessions (name, created_at, last_active) VALUES (?, ?, ?)", (new_name, now, now))
        new_id = cur.lastrowid
        conn.commit()
        conn.close()
        
        return jsonify({"success": True, "session_id": new_id, "name": new_name})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/character/<path:folder>/session/delete', methods=['POST'])
def api_delete_session(folder: str):
    try:
        data = request.json
        session_id = data.get('session_id')
        
        db_path = get_character_memory_db(folder)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        
        # Delete memories first
        cur.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        # Delete session
        cur.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
        

# NEW: API endpoint to get current chat settings
@app.route('/api/chat/settings', methods=['GET'])
def api_get_chat_settings():
    try:
        # These values are taken from your current constants and functions.
        # If you change your model logic later, you only need to update it here.
        model_name = "deepseek-ai/DeepSeek-V3-0324-TEE" # As defined in the `call_chutes` function
        provider_name = "Chutes.ai" # Inferred from the CHUTES_API_URL

        return jsonify({
            "success": True,
            "model": model_name,
            "provider": provider_name
        })
    except Exception as e:
        log.exception(f"Error in /api/chat/settings: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

def extract_card_name_from_url(url: str) -> str:
    """
    Extracts a readable card name from a CharHub/Tavern URL.
    e.g. ".../rika-school-s-nerdy-d72aea4e68b4/..." -> "Rika School S Nerdy"
    """
    if not url or not isinstance(url, str):
        return ""
    try:
        # Split by slash to find the folder name containing the slug
        parts = url.split('/')
        slug_candidate = ""
        
        # Iterate backwards, skipping the filename (last item)
        # We look for the segment containing the name (e.g., rika-school-s-nerdy-d72aea4e...)
        for part in reversed(parts[:-1]):
            if part and len(part) > 0:
                slug_candidate = part
                break
        
        if slug_candidate:
            # Remove trailing hash (hyphen + 12 hex chars) common in CharHub URLs
            # Example: rika-school-s-nerdy-d72aea4e68b4 -> rika-school-s-nerdy
            clean_slug = re.sub(r'-[a-f0-9]{12}$', '', slug_candidate)
            
            # Replace separators with spaces
            clean_name = clean_slug.replace('-', ' ').replace('_', ' ')
            
            # Capitalize words (Title Case)
            return clean_name.title()
            
    except Exception as e:
        log.warning(f"Failed to extract name from URL: {e}")
    return ""
    

def sync_hf_characters():
    """
    Connects to the private Hugging Face dataset, lists JSON files in the 
    'Characters' folder, and downloads them to the local characters directory.
    """
    log.info("--- Starting Hugging Face Character Sync ---")
    
    if "YOUR_HUGGING_FACE_TOKEN_HERE" in HF_TOKEN or not HF_TOKEN:
        log.warning("HF_TOKEN is not set. Skipping Hugging Face sync.")
        return

    try:
        # 1. List files in the repository
        all_files = list_repo_files(
            repo_id=HF_REPO_ID, 
            repo_type="dataset", 
            token=HF_TOKEN
        )

        # 2. Filter for files inside the 'Characters' folder that end in .json
        char_files = [f for f in all_files if f.startswith(HF_DATASET_FOLDER) and f.endswith(".json")]

        if not char_files:
            log.info("No character files found in remote dataset folder.")
            return

        count = 0
        for file_path in char_files:
            try:
                # file_path looks like: "Characters/MyChar.json"
                filename = os.path.basename(file_path) # "MyChar.json"
                char_name_clean = os.path.splitext(filename)[0] # "MyChar"
                
                # Create the slug/folder name exactly like your create logic
                folder_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", char_name_clean)
                
                # Define local path: characters/MyChar/MyChar.json
                local_char_dir = os.path.join(CHARACTERS_DIR, folder_name)
                os.makedirs(local_char_dir, exist_ok=True)
                local_file_path = os.path.join(local_char_dir, f"{folder_name}.json")

                # 3. Download the file
                log.info(f"Downloading {filename} from Hugging Face...")
                
                downloaded_path = hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=file_path,
                    repo_type="dataset",
                    token=HF_TOKEN,
                    local_dir=CHARACTERS_DIR, 
                    local_dir_use_symlinks=False
                )

                # 4. PROCESS THE JSON
                with open(downloaded_path, 'r', encoding='utf-8') as f:
                    raw_content = json.load(f)

                # Detect if this is V2 format (wrapped in "data")
                if 'data' in raw_content and isinstance(raw_content['data'], dict):
                    final_content = raw_content['data']
                    
                    # Ensure 'settings' block exists if it's missing from V2 data
                    if 'settings' not in final_content:
                        final_content['settings'] = {
                            "avatar": final_content.get('avatar', ''),
                            "tags": final_content.get('tags', []),
                            "creator_notes": final_content.get('creator_notes', ''),
                            "alternate_greetings": final_content.get('alternate_greetings', [])
                        }
                else:
                    # It's already flat (V1 or custom), use as is
                    final_content = raw_content

                # --- START: NAME EXTRACTION LOGIC ---
                # Get the avatar URL
                avatar_url = final_content.get('settings', {}).get('avatar') or final_content.get('avatar', '')
                
                # 1. Try to get a clean "Card Name" from the URL (e.g. "Rika School Nerdy")
                derived_card_name = extract_card_name_from_url(avatar_url)
                
                # 2. Get the short "Chat Name" from the JSON (e.g. "Rika")
                # Fallback to derived name if JSON name is missing
                short_chat_name = final_content.get('name', derived_card_name) 

                if derived_card_name:
                    # Set the UI Title (Character Card Name)
                    final_content['settings']['card_name'] = derived_card_name
                    
                    # Explicitly set display_name to the short name so chat uses "Rika"
                    if 'display_name' not in final_content['settings'] or not final_content['settings']['display_name']:
                        final_content['settings']['display_name'] = short_chat_name
                # --- END: NAME EXTRACTION LOGIC ---

                # 5. Save the FIXED content
                with open(local_file_path, 'w', encoding='utf-8') as f:
                    json.dump(final_content, f, indent=2)
                
                # Initialize memory DB for the new character
                init_memory_db(folder_name)
                
                count += 1

            except Exception as e_inner:
                log.error(f"Failed to process remote file {file_path}: {e_inner}")

        log.info(f"--- Hugging Face Sync Complete. Updated/Added {count} characters. ---")

    except Exception as e:
        log.error(f"Critical Error syncing with Hugging Face: {e}")
        
def run_flask_server():
    log.info("Starting Flask Server on 0.0.0.0:5000...")
    # debug=True allows you to see errors in the browser
    # host='0.0.0.0' makes it accessible if you are running this on a cloud server (like Replit/Codespaces)
    app.run(host='0.0.0.0', port=5000, debug=True)

    
def main():
    os.makedirs(CHARACTERS_DIR, exist_ok=True)
    # sync_hf_characters()
    if len(sys.argv) > 1 and sys.argv[1] == '--terminal':
        print("Starting in Terminal Mode")
        # The terminal code (main_loop, etc.) should be pasted here
        # For now, we just indicate it would run
        print("Terminal mode not fully included in this snippet. Please run the web server.")
    else:
        print("Starting in Web Server Mode")
        run_flask_server()

if __name__ == "__main__":
    main()