"""
app.py — AI Drawing Assistant: Sketch-to-Image Search
======================================================
Draw on canvas OR capture a paper sketch with camera.
Groq Vision (Llama 4 Scout) reads the sketch and generates a search query.
Sentence-transformers finds the top 5 matching real photos from 50k COCO images.

Usage:
  1. Set GROQ_API_KEY and NGROK_TOKEN in config.py (or as env variables)
  2. Run: python app.py
  3. Open the ngrok public URL in your browser (or localhost:5000 on Jetson)
"""

import os
import base64
import pickle
import io

import numpy as np
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from pyngrok import ngrok, conf
from sentence_transformers import SentenceTransformer
from PIL import Image

# ── Config ────────────────────────────────────────────────────
try:
    from config import GROQ_API_KEY, NGROK_TOKEN
except ImportError:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
    NGROK_TOKEN  = os.environ.get("NGROK_TOKEN",  "YOUR_NGROK_TOKEN_HERE")

INDEX_FILE        = "./image_index.pkl"
GROQ_URL          = "https://api.groq.com/openai/v1/chat/completions"
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
PORT              = 5000

# ── Load Index ────────────────────────────────────────────────
print("Loading image index...")
if not os.path.exists(INDEX_FILE):
    raise FileNotFoundError(
        f"Index not found: {INDEX_FILE}\n"
        "Run  python build_index.py  first to build the 50k COCO index."
    )
with open(INDEX_FILE, "rb") as f:
    idx = pickle.load(f)

EMB    = np.array(idx["embeddings"])
CAPS   = idx["captions"]
FILES  = idx["files"]
SPLITS = idx["splits"]

# Normalize once for cosine similarity
EMB = EMB / np.linalg.norm(EMB, axis=1, keepdims=True)
print(f"✅ Index loaded — {len(FILES):,} images ready for search")

print("Loading sentence model...")
search_model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Sentence model loaded")

# ── HTML UI ───────────────────────────────────────────────────
with open("templates/index.html", "r") as f:
    HTML = f.read()

# ── Helper Functions ──────────────────────────────────────────

def describe_sketch(image_b64: str) -> tuple[str, int]:
    """
    Send sketch to Groq Vision (Llama 4 Scout).
    Returns (search_query, tokens_used).
    """
    payload = {
        "model": GROQ_VISION_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
                {
                    "type": "text",
                    "text": (
                        "This is a hand-drawn sketch. Look at it carefully and identify "
                        "the main object or scene being drawn. "
                        "Return ONLY a short search query (3-7 words) that would find a "
                        "real matching photograph of this subject. "
                        "Examples: 'red car on road', 'dog running in park', 'sun in blue sky', 'bicycle on street'. "
                        "No explanation, no punctuation, just the query."
                    ),
                },
            ],
        }],
        "temperature": 0.2,
        "max_tokens": 30,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    r = requests.post(GROQ_URL, headers=headers, json=payload, timeout=20)
    result = r.json()
    if r.status_code != 200:
        err = result.get("error", {}).get("message", "Vision API error")
        raise Exception(f"Groq Vision error: {err}")
    query  = result["choices"][0]["message"]["content"].strip().strip('.').strip('"\'')
    tokens = result.get("usage", {}).get("total_tokens", 0)
    print(f"  Vision query: \"{query}\"")
    return query, tokens


def fetch_coco_image(filename: str, split: str) -> str | None:
    """Fetch a single COCO image from CDN and return base64 JPEG string."""
    url = f"http://images.cocodataset.org/{split}/{filename}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((512, 512))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        print(f"  Fetch error for {filename}: {e}")
    return None


def find_top_images(query: str, top_k: int = 5) -> list[dict]:
    """Semantic cosine similarity search over 50k COCO captions."""
    q_emb = search_model.encode([query])
    q_emb = q_emb / np.linalg.norm(q_emb)
    scores = (EMB @ q_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][: top_k * 2]

    results = []
    for i in top_idx:
        if len(results) >= top_k:
            break
        fname = FILES[i]
        split = SPLITS[i]
        cap   = CAPS[i]
        score = float(scores[i])
        print(f"  [{split}] {fname}  score={score:.3f}  caption={cap[:50]}")
        b64 = fetch_coco_image(fname, split)
        if b64:
            results.append({"caption": cap, "score": score, "image_b64": b64})
    return results


# ── Flask App ─────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    return HTML


@app.route("/enhance", methods=["POST"])
def enhance():
    try:
        data       = request.get_json()
        image_data = data.get("image", "")

        # Strip data-URL prefix
        image_b64 = image_data.split(",", 1)[1] if "," in image_data else image_data
        if not image_b64:
            return jsonify({"error": "No image received"}), 400

        # Step 1 — Groq Vision reads the sketch
        print("[1/2] Sending sketch to Groq Vision...")
        query, tokens = describe_sketch(image_b64)

        # Step 2 — Semantic search in local 50k index
        print(f"[2/2] Searching {len(FILES):,} images for: \"{query}\"...")
        top_results = find_top_images(query, top_k=5)
        best = top_results[0] if top_results else {}
        print(f"[2/2] Best match: {best.get('caption', 'none')[:60]}")

        return jsonify({
            "success":         True,
            "search_query":    query,
            "prompt_used":     query,
            "top_results":     top_results,
            "generated_image": best.get("image_b64"),
            "image_error":     None if top_results else "No matching images found",
            "tokens_used":     tokens,
            "total_images":    len(FILES),
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "vision_model": GROQ_VISION_MODEL,
        "dataset_size": len(FILES),
    })


# ── Entry Point ───────────────────────────────────────────────
if __name__ == "__main__":
    if NGROK_TOKEN and NGROK_TOKEN != "YOUR_NGROK_TOKEN_HERE":
        conf.get_default().auth_token = NGROK_TOKEN
        ngrok.kill()
        public_url = ngrok.connect(PORT)
        print("\n" + "=" * 65)
        print("🎨 AI Drawing Assistant — LOCAL DATASET SEARCH is LIVE!")
        print("=" * 65)
        print(f"🌐 Public URL : {public_url}")
        print(f"🤖 Vision     : {GROQ_VISION_MODEL}")
        print(f"🖼  Dataset    : COCO train+val2017 — {len(FILES):,} images")
        print("=" * 65 + "\n")
    else:
        print(f"\n🎨 AI Drawing Assistant running at http://localhost:{PORT}")
        print("   (No ngrok token set — local access only)\n")

    app.run(port=PORT, use_reloader=False)
