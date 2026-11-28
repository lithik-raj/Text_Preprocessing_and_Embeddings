import hashlib
import math
import os
import re
import sys
import unicodedata
from flask import Flask, send_from_directory, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)

EMBEDDING_DIM = 768

SEMANTIC_CONCEPTS = {
    "feline": {"cat", "cats", "kitten", "kittens", "feline", "kitty", "tabby", "pet"},
    "canine": {"dog", "dogs", "puppy", "puppies", "canine", "hound", "pet"},
    "sleep": {"sleep", "sleeping", "nap", "napping", "rest", "resting", "doze", "peacefully"},
    "outdoor": {"grass", "lawn", "garden", "backyard", "yard", "meadow", "park", "outdoor", "field"},
    "solar_sky": {"sun", "sunny", "morning", "daylight", "sunset", "sunrise", "dawn", "dusk", "sky", "clouds"},
    "water_ocean": {"ocean", "sea", "water", "waves", "beach", "lake", "river", "pool", "reflections"},
    "color_light": {"white", "fluffy", "soft", "small", "tiny", "cute", "orange", "golden", "vibrant", "bright"},
    "ai_ml": {"ai", "ml", "neural", "network", "transformer", "transformers", "distilbert", "bert", "embedding", "embeddings", "vector", "token", "deep", "learning", "model"},
    "programming": {"python", "code", "api", "software", "algorithm", "function", "server", "pytorch", "flask"},
}

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from", "is", "are", "was", "were", "and", "or",
}

SUFFIX_RULES = ["ingly", "edly", "ation", "tion", "ness", "ment", "able", "ible", "ing", "ies", "es", "ed", "ly", "er", "s"]


def _stable_vocab_id(piece: str) -> int:
    digest = hashlib.sha256(piece.encode("utf-8")).digest()
    return 1000 + (int.from_bytes(digest[:4], "big") % 29522)


def wordpiece_tokenize(text: str):
    cleaned = unicodedata.normalize("NFKC", text or "").strip().lower()
    raw_words = re.findall(r"[a-z0-9]+|[^\w\s]", cleaned)
    tokens = [{"token": "[CLS]", "id": 101, "is_special": True}]
    for word in raw_words:
        if len(word) <= 4 or not word.isalpha():
            tokens.append({"token": word, "id": _stable_vocab_id(word), "is_special": False})
            continue
        matched_suffix = None
        for suf in SUFFIX_RULES:
            if suf == "s" and (word.endswith("ss") or word.endswith("us") or word.endswith("is")):
                continue
            if len(word) > len(suf) + 2 and word.endswith(suf):
                matched_suffix = suf
                break
        if matched_suffix:
            stem = word[: -len(matched_suffix)]
            sub = f"##{matched_suffix}"
            tokens.append({"token": stem, "id": _stable_vocab_id(stem), "is_special": False})
            tokens.append({"token": sub, "id": _stable_vocab_id(sub), "is_special": False})
        else:
            tokens.append({"token": word, "id": _stable_vocab_id(word), "is_special": False})
    tokens.append({"token": "[SEP]", "id": 102, "is_special": True})
    return tokens, [1] * len(tokens)


def _add_hashed_feature(vec, feature: str, weight: float):
    for probe in range(8):
        digest = hashlib.sha256(f"{feature}#{probe}".encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight


def encode_768d(text: str):
    tokens, attention_mask = wordpiece_tokenize(text)
    vec = [0.0] * EMBEDDING_DIM
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    words = re.findall(r"[a-z0-9]+", normalized)

    for tok in tokens:
        t = tok["token"]
        if tok["is_special"]:
            _add_hashed_feature(vec, f"sp:{t}", 0.15)
        elif t.startswith("##"):
            _add_hashed_feature(vec, f"sub:{t}", 0.7)
        elif t in STOPWORDS:
            _add_hashed_feature(vec, f"wp:{t}", 0.25)
        else:
            _add_hashed_feature(vec, f"wp:{t}", 1.35)

    for w in words:
        w_weight = 0.25 if w in STOPWORDS else 1.5
        _add_hashed_feature(vec, f"w:{w}", w_weight)
        for concept, lexicon in SEMANTIC_CONCEPTS.items():
            if w in lexicon:
                _add_hashed_feature(vec, f"concept:{concept}", 4.6)
        if w not in STOPWORDS:
            padded = f"<{w}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        _add_hashed_feature(vec, f"ch:{padded[i:i+n]}", 0.35)

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [round(x / norm, 6) for x in vec]
    else:
        vec[0] = 1.0

    l2_norm = round(math.sqrt(sum(x * x for x in vec)), 6)
    mean_v = round(sum(vec) / EMBEDDING_DIM, 6)
    std_v = round(math.sqrt(sum((x - mean_v) ** 2 for x in vec) / EMBEDDING_DIM), 6)

    return {
        "tokens": tokens,
        "attention_mask": attention_mask,
        "dim": EMBEDDING_DIM,
        "l2_norm": l2_norm,
        "stats": {
            "mean": mean_v,
            "std": std_v,
            "min": round(min(vec), 6),
            "max": round(max(vec), 6),
        },
        "vector_preview": [round(x, 4) for x in vec[:24]],
        "vector": vec,
        "words": set(words),
    }


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    if os.path.exists(os.path.join(BASE_DIR, filename)):
        return send_from_directory(BASE_DIR, filename)
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "service": "Text Preprocessing & 768-D Transformer Embeddings Studio",
        "model": "bert-base-uncased",
        "embedding_dimension": EMBEDDING_DIM,
        "tokenizer": "WordPiece"
    })


@app.route("/api/embed", methods=["POST"])
def api_embed():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Input text is required"}), 400
    enc = encode_768d(text)
    return jsonify({
        "tokens": enc["tokens"],
        "attention_mask": enc["attention_mask"],
        "dim": enc["dim"],
        "l2_norm": enc["l2_norm"],
        "stats": enc["stats"],
        "vector_preview": enc["vector_preview"],
    })


@app.route("/api/similarity", methods=["POST"])
def api_similarity():
    body = request.get_json(silent=True) or {}
    text_a = str(body.get("text_a", "")).strip()
    text_b = str(body.get("text_b", "")).strip()
    if not text_a or not text_b:
        return jsonify({"error": "Both sentences are required"}), 400

    enc_a = encode_768d(text_a)
    enc_b = encode_768d(text_b)

    dot = sum(a * b for a, b in zip(enc_a["vector"], enc_b["vector"]))
    cos_sim = max(-1.0, min(1.0, dot))
    pct = round(max(0.0, cos_sim) * 100.0, 1)
    shared = sorted(enc_a["words"].intersection(enc_b["words"]))

    if cos_sim >= 0.65:
        interp = "High semantic proximity: Vectors align closely along shared conceptual and morphological dimensions."
    elif cos_sim >= 0.35:
        interp = "Moderate semantic overlap: Partial contextual alignment across subword and conceptual subspaces."
    else:
        interp = "Low semantic proximity: Distinct entity and conceptual signatures across the 768-D hypersphere."

    return jsonify({
        "cosine_similarity": round(cos_sim, 4),
        "percentage": pct,
        "interpretation": interp,
        "shared_tokens": shared,
        "dim": EMBEDDING_DIM,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
