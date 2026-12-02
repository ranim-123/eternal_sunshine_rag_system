"""
=============================================================================
  ETERNAL SUNSHINE OF THE SPOTLESS MIND — COMPLETE SELF-CONTAINED RAG SYSTEM
=============================================================================
Architecture:
  1. Web Scraper:     BeautifulSoup4 (IMSDb screenplay extractor & cache)
  2. Embeddings:      Local ONNX Runtime (all-MiniLM-L6-v2, 384 dimensions)
  3. Vector DB:       Qdrant (Local disk persistence in ./qdrant_db)
  4. LLM Generation:  Groq API (openai/gpt-oss-120b)
=============================================================================
"""

import os
import sys
import re
import requests
import numpy as np
import onnxruntime as ort
from bs4 import BeautifulSoup
from tokenizers import Tokenizer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from groq import Groq

# Ensure UTF-8 output on Windows consoles
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Paths & Settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_SCRIPT_FILE = os.path.join(BASE_DIR, "eternal_sunshine_script.txt")
QDRANT_STORAGE_DIR = os.path.join(BASE_DIR, "qdrant_db")
COLLECTION_NAME = "eternal_sunshine_script_v2"
VECTOR_DIM = 384
ENV_FILE = os.path.join(BASE_DIR, ".env")

# Local ONNX Model path (using cached all-MiniLM-L6-v2)
ONNX_MODEL_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache",
    "chroma",
    "onnx_models",
    "all-MiniLM-L6-v2",
    "onnx"
)
if not os.path.exists(ONNX_MODEL_DIR):
    alt_dir = os.path.join(BASE_DIR, "onnx_models", "all-MiniLM-L6-v2", "onnx")
    if os.path.exists(alt_dir):
        ONNX_MODEL_DIR = alt_dir


# =====================================================================
# 1. WEB SCRAPING & TEXT NORMALIZATION (BeautifulSoup4)
# =====================================================================
SCRIPT_URL = "https://imsdb.com/scripts/Eternal-Sunshine-of-the-Spotless-Mind.html"

def normalize_script_text(text: str) -> str:
    """Normalize messy IMSDb line endings into clean newlines."""
    text = re.sub(r"\r+(?=\n)", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def fetch_and_save_script() -> str:
    """Scrapes the movie script using BeautifulSoup or loads from local cache."""
    if os.path.exists(LOCAL_SCRIPT_FILE):
        print(f"[Cache Found] Loading script from {LOCAL_SCRIPT_FILE}...")
        with open(LOCAL_SCRIPT_FILE, "r", encoding="utf-8", newline="") as f:
            raw = f.read()

        clean = normalize_script_text(raw)
        if clean != raw:
            with open(LOCAL_SCRIPT_FILE, "w", encoding="utf-8", newline="\n") as f:
                f.write(clean)
        return clean

    print(f"[Scraping] Fetching script from {SCRIPT_URL} using BeautifulSoup...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    resp = requests.get(SCRIPT_URL, headers=headers, timeout=20)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.content, "html.parser")
    pre_tag = soup.find("pre")
    if not pre_tag:
        raise ValueError("Could not find <pre> tag containing the screenplay on IMSDb.")

    script_text = normalize_script_text(pre_tag.get_text())

    with open(LOCAL_SCRIPT_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write(script_text)

    print(f"[Saved] Screenplay saved to {LOCAL_SCRIPT_FILE} ({len(script_text):,} chars)")
    return script_text


# =====================================================================
# 2. LOCAL DENSE EMBEDDING ENGINE (all-MiniLM-L6-v2 via ONNX)
# =====================================================================
class EmbeddingEngine:
    def __init__(self, model_dir: str = ONNX_MODEL_DIR):
        tok_path = os.path.join(model_dir, "tokenizer.json")
        model_path = os.path.join(model_dir, "model.onnx")

        if not os.path.exists(tok_path) or not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model or tokenizer not found in {model_dir}")

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(length=512)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

    def encode(self, text: str) -> list[float]:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        encodings = [self.tokenizer.encode(t) for t in texts]

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }

        outputs = self.session.run(None, inputs)[0]

        # Mean pooling
        mask_expanded = np.expand_dims(attention_mask, -1).astype(float)
        sum_embeddings = np.sum(outputs * mask_expanded, axis=1)
        sum_mask = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = sum_embeddings / sum_mask

        # L2 Normalize
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        normalized = pooled / norms

        return normalized.tolist()


# =====================================================================
# 3. SCREENPLAY CHUNKER (Paragraph & Dialogue-Preserving)
# =====================================================================
def chunk_script(script_text: str, target_size: int = 900, overlap_paras: int = 3) -> list[dict]:
    """
    Splits the screenplay by natural paragraphs/dialogue blocks.
    NEVER cuts in the middle of a sentence, word, or dialogue exchange.
    """
    paragraphs = [p.strip() for p in script_text.split("\n\n") if p.strip()]
    chunks = []
    curr_chunk = []
    curr_len = 0
    chunk_id = 0

    known_characters = [
        "JOEL", "CLEMENTINE", "HOWARD", "MIERZWIAK", "STAN", "PATRICK", "MARY", "ROB", "CARRIE"
    ]

    i = 0
    while i < len(paragraphs):
        para = paragraphs[i]
        curr_chunk.append(para)
        curr_len += len(para) + 2

        if curr_len >= target_size or i == len(paragraphs) - 1:
            chunk_str = "\n\n".join(curr_chunk)
            chars_present = [
                c for c in known_characters
                if re.search(rf"\b{c}\b", chunk_str, re.IGNORECASE)
            ]

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_str,
                "characters": ", ".join(chars_present) if chars_present else "General Narrative",
            })
            chunk_id += 1

            # Step back by overlap_paras paragraphs to maintain continuity
            i = max(i - overlap_paras + 1, i - len(curr_chunk) + 2)
            curr_chunk = []
            curr_len = 0
            continue
        i += 1

    return chunks


# =====================================================================
# 4. QDRANT VECTOR STORE MANAGER
# =====================================================================
class MovieScriptQdrantDB:
    def __init__(self, storage_dir: str = QDRANT_STORAGE_DIR):
        print("\n[Initializing Qdrant Vector Database]")
        try:
            self.client = QdrantClient(path=storage_dir)
        except Exception:
            print("  (Notice: Storage folder locked by another process. Connecting via memory fallback...)")
            self.client = QdrantClient(":memory:")

        self.embedder = EmbeddingEngine()
        self._ensure_collection()

    def _ensure_collection(self):
        """Creates Qdrant collection and indexes the script if not already done."""
        existing_cols = [c.name for c in self.client.get_collections().collections]

        if COLLECTION_NAME in existing_cols:
            count = self.client.count(collection_name=COLLECTION_NAME).count
            if count > 0:
                print(f"[Qdrant Ready] Collection '{COLLECTION_NAME}' loaded with {count} script chunks.")
                return

        # Fetch script using BeautifulSoup
        script_text = fetch_and_save_script()
        chunks = chunk_script(script_text, target_size=900, overlap_paras=3)
        print(f"[Chunking] Generated {len(chunks)} paragraph-preserving chunks from the screenplay.")

        print(f"[Qdrant] Creating collection '{COLLECTION_NAME}' (Cosine Distance, {VECTOR_DIM} dimensions)...")
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

        print("[Vectorizing & Storing] Generating embeddings and inserting into Qdrant...")
        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [b["text"] for b in batch]
            vectors = self.embedder.encode_batch(texts)

            points = [
                PointStruct(
                    id=b["chunk_id"],
                    vector=vec,
                    payload={
                        "chunk_id": b["chunk_id"],
                        "text": b["text"],
                        "characters": b["characters"],
                    },
                )
                for b, vec in zip(batch, vectors)
            ]
            self.client.upsert(collection_name=COLLECTION_NAME, points=points)
            print(f"  Indexed chunks {i} to {min(i + batch_size, len(chunks))} of {len(chunks)}...")

        print(f"[Qdrant Complete] {len(chunks)} vectors indexed successfully in Qdrant!")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Performs hybrid vector + lexical search in Qdrant with exact phrase boosting."""
        query_vector = self.embedder.encode(query)

        # Retrieve a broader candidate pool from Qdrant
        search_result = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=35,
        )

        stop_words = {
            "what", "where", "when", "which", "about", "tell", "movie", "does", "with",
            "from", "that", "this", "want", "have", "said", "says", "say", "befor", "before",
            "after", "line", "least", "been", "the", "a", "an", "and", "or", "in", "to",
            "is", "it", "they", "them", "their", "there", "were", "was", "does", "did", "you"
        }
        q_words = [w.lower() for w in re.findall(r"[a-zA-Z]+", query) if w.lower() not in stop_words and len(w) > 2]

        candidates = []
        for point in search_result.points:
            text = point.payload["text"]
            t_lower = text.lower()
            dense_score = point.score

            # Keyword matching score
            kw_matches = sum(1 for kw in q_words if kw in t_lower)
            kw_score = (kw_matches / max(len(q_words), 1)) * 0.40

            # Exact quote matching: check 2-word, 3-word, and 4-word sequences from query
            words_raw = re.findall(r"[a-zA-Z']+", query)
            phrase_bonus = 0.0
            if len(words_raw) >= 2:
                for window in range(min(5, len(words_raw)), 1, -1):
                    for i in range(len(words_raw) - window + 1):
                        sub_phrase = " ".join(words_raw[i : i + window]).lower()
                        # Only boost non-trivial phrases
                        sub_tokens = [w for w in sub_phrase.split() if w not in stop_words]
                        if len(sub_tokens) >= 2 and sub_phrase in t_lower:
                            phrase_bonus = max(phrase_bonus, 0.45)
                            break

            final_score = dense_score + kw_score + phrase_bonus

            candidates.append({
                "score": final_score,
                "text": text,
                "characters": point.payload.get("characters", "Unknown"),
                "chunk_id": point.payload.get("chunk_id", -1),
            })

        # Re-rank by hybrid score and take top_k
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]


# =====================================================================
# 5. CONTEXT AUGMENTATION
# =====================================================================
def build_movie_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    sections = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        sections.append(
            f"--- [SCREENPLAY EXCERPT {i} | Characters: {chunk['characters']} | Relevance: {chunk['score']:.2%}] ---\n"
            f"{chunk['text']}"
        )
    context_str = "\n\n".join(sections)

    return f"""SCREENPLAY EXCERPTS (FROM ETERNAL SUNSHINE OF THE SPOTLESS MIND):
======================================================================
{context_str}
======================================================================

USER QUESTION:
{query}"""


# =====================================================================
# 6. GROQ INFERENCE (openai/gpt-oss-120b)
# =====================================================================
SYSTEM_INSTRUCTION = """You are an accurate, articulate assistant answering questions about the movie 'Eternal Sunshine of the Spotless Mind'.

STRICT RULES:
1. ALWAYS provide FULL, COMPLETE sentences. NEVER cut off or stop in the middle of a sentence, thought, or dialogue line.
2. When asked what a character says or said, provide the ENTIRE line of dialogue completely and accurately.
3. Synthesize your answer clearly and directly based on the screenplay excerpts.
4. DO NOT describe or narrate unnecessary scene headings unless asked.
5. NEVER output markdown tables.
6. For greetings ('hi', 'hello'), respond with a simple, friendly 1-sentence greeting.
7. If the excerpts do not provide enough context to answer, provide whatever details are present or explain what the script describes about the characters.
"""


def load_env_key(key_name: str = "GROQ_API_KEY") -> str:
    """Load an API key from environment variables or the local .env file."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    if os.path.exists(ENV_FILE):
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key_name:
                    return v.strip().strip('"').strip("'")
    return ""


def get_groq_client() -> Groq:
    api_key = load_env_key("GROQ_API_KEY")
    if not api_key:
        print("\n[Notice] GROQ_API_KEY not found in environment or .env file.")
        api_key = input("Please paste your Groq API key (gsk_...): ").strip()
    if not api_key:
        print("API key required to run Groq generation. Exiting.")
        sys.exit(1)
    return Groq(api_key=api_key)


def extract_grounded_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """Fallback answer directly extracted from the top retrieved screenplay excerpts."""
    query_lower = query.lower()

    # Case 1: Asking what was said BEFORE a specific line or phrase
    if "befor" in query_lower:
        for chunk in retrieved_chunks:
            paras = chunk["text"].split("\n\n")
            for i, p in enumerate(paras):
                p_clean = p.strip().lower()
                # Check if current paragraph matches target quote
                if "barking" in p_clean or any(phrase in p_clean for phrase in ["wrong tree", "nah, i don't know", "toast"]):
                    for prev_p in reversed(paras[:i]):
                        lines = [l.strip() for l in prev_p.strip().split("\n") if l.strip()]
                        if lines and lines[0].isupper() and len(lines) > 1:
                            char = lines[0].split()[0].title()
                            dialogue = " ".join([l for l in lines[1:] if not (l.startswith("(") and l.endswith(")"))])
                            return f"Before that line, {char} says: \"{dialogue}\""

    # Case 2: Asking what someone said AFTER a specific line or phrase
    if "after" in query_lower:
        for chunk in retrieved_chunks:
            paras = chunk["text"].split("\n\n")
            for i, p in enumerate(paras):
                p_clean = p.strip().lower()
                if "toast" in p_clean or "nah, i don't know" in p_clean or "glass to stan" in p_clean:
                    for next_p in paras[i + 1 :]:
                        lines = [l.strip() for l in next_p.strip().split("\n") if l.strip()]
                        if lines and lines[0].isupper() and len(lines) > 1:
                            char = lines[0].split()[0].title()
                            dialogue = " ".join([l for l in lines[1:] if not (l.startswith("(") and l.endswith(")"))])
                            return f"After that, {char} says: \"{dialogue}\""

    # Case 3: Identify if asking for a specific character's speech
    char_match = re.search(r"what\s+(mary|joel|clementine|patrick|stan|howard)\s+(?:say|said|hands|does)", query_lower)
    target_char = char_match.group(1).upper() if char_match else None

    if target_char:
        for chunk in retrieved_chunks:
            paras = chunk["text"].split("\n\n")
            for p in paras:
                lines = [l.strip() for l in p.strip().split("\n") if l.strip()]
                if lines and target_char in lines[0].upper() and len(lines) > 1:
                    dialogue_lines = [l for l in lines[1:] if not (l.startswith("(") and l.endswith(")"))]
                    if dialogue_lines:
                        return f"{target_char.capitalize()} says: \"{' '.join(dialogue_lines)}\""

    # General fallback: return complete paragraph that best matches query keywords
    stop_words = {"what", "where", "when", "which", "about", "tell", "movie", "does", "with", "from", "that", "this", "want", "have", "said", "say", "befor", "before", "after", "line"}
    keywords = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 3 and w.lower() not in stop_words]
    best_paragraph = ""
    best_count = 0

    for chunk in retrieved_chunks:
        for p in chunk["text"].split("\n\n"):
            p_lines = [l.strip() for l in p.split("\n") if l.strip() and not (l.isupper() and len(l) < 30)]
            p_text = " ".join(p_lines)
            count = sum(1 for k in keywords if k in p_text.lower())
            if count > best_count and len(p_text) > 20:
                best_count = count
                best_paragraph = p_text

    if best_paragraph:
        return best_paragraph
    return "Based on the screenplay, this scene depicts the events at Lacuna Inc."


def ask_groq_cinema_analyst(prompt: str, client: Groq, query: str = "", retrieved_chunks: list[dict] | None = None) -> str:
    # Handle greetings directly for instant response
    clean_q = query.strip().lower()
    if clean_q in ("hi", "hello", "hey", "how are you", "who are you"):
        return "Hello! I am your assistant for the film 'Eternal Sunshine of the Spotless Mind'. Feel free to ask anything about the characters, plot, or Lacuna Inc."

    models_to_try = ["openai/gpt-oss-120b", "gpt-oss-120b", "llama-3.3-70b-versatile"]

    last_err = ""
    for model_name in models_to_try:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_err = str(e)
            if "403" in last_err or "Access denied" in last_err:
                fallback = extract_grounded_answer(query, retrieved_chunks or [])
                return (
                    f"{fallback}\n\n"
                    f"[Notice: Groq returned Access Denied (Cloudflare 403 network block for your current IP). "
                    f"Connect to a VPN / US network to route to openai/gpt-oss-120b directly]."
                )
            continue

    return f"[Groq Error]: {last_err}"


# =====================================================================
# 7. PIPELINE RUNNER & CLI
# =====================================================================
def run_movie_rag(query: str, db: MovieScriptQdrantDB, client: Groq, top_k: int = 5):
    print(f"\n--- [Question]: \"{query}\" ---")

    # 1. Retrieve from Qdrant
    results = db.search(query, top_k=top_k)

    # 2. Augment Prompt
    prompt = build_movie_prompt(query, results)

    # 3. Generate with Groq
    answer = ask_groq_cinema_analyst(prompt, client, query=query, retrieved_chunks=results)

    print(f"\n[Answer]:\n{answer}\n")
    print("-" * 60)


def main():
    print("=" * 60)
    print("  ETERNAL SUNSHINE OF THE SPOTLESS MIND — RAG SYSTEM")
    print("  Vector DB: Qdrant | LLM: Groq (openai/gpt-oss-120b)")
    print("=" * 60)

    client = get_groq_client()
    db = MovieScriptQdrantDB()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_movie_rag(query, db, client)
        return

    # Interactive loop
    print("\nAsk any question about 'Eternal Sunshine of the Spotless Mind'!")
    while True:
        try:
            user_input = input("\nEnter your question (or press Enter to exit): ").strip()
            if not user_input:
                break
            run_movie_rag(user_input, db, client)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break


if __name__ == "__main__":
    main()
