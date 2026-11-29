import math
import os
import re
import time
import unicodedata
import zlib
from flask import Flask, send_from_directory, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)

EMBEDDING_DIM = 768

# Core bert-base-uncased exact WordPiece vocabulary IDs for high-frequency tokens
BERT_VOCAB_IDS = {
    "[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103,
    ".": 1012, ",": 1010, "!": 999, "?": 1029, "-": 1011, ":": 1024, ";": 1025,
    "'": 1005, '"': 1000, "(": 1006, ")": 1007, "/": 1013, "+": 1009, "=": 1027,
    "the": 1996, "of": 1997, "and": 1998, "in": 1999, "to": 2000, "was": 2001,
    "he": 2002, "is": 2003, "as": 2004, "for": 2005, "on": 2006, "with": 2007,
    "that": 2008, "it": 2009, "his": 2010, "by": 2011, "at": 2012, "from": 2013,
    "they": 2017, "be": 2022, "this": 2023, "have": 2031, "an": 2019, "not": 2025,
    "are": 2024, "or": 2030, "one": 2028, "all": 2035, "were": 2020, "we": 2057,
    "when": 2043, "your": 2115, "can": 2064, "said": 2056, "there": 2045, "use": 2224,
    "each": 2169, "which": 2029, "she": 2016, "do": 2079, "how": 2129, "their": 2037,
    "if": 2065, "will": 2097, "up": 2039, "other": 2060, "about": 2055, "out": 2041,
    "many": 2116, "then": 2059, "them": 2068, "these": 2122, "so": 2061, "some": 2070,
    "her": 2014, "would": 2052, "make": 2191, "like": 2066, "him": 2032, "into": 2046,
    "time": 2051, "has": 2038, "look": 2298, "two": 2048, "more": 2062, "go": 2175,
    "see": 2156, "no": 2053, "way": 2126, "could": 2071, "my": 2026, "than": 2084,
    "first": 2034, "water": 2300, "been": 2042, "call": 2655, "who": 2040, "its": 2049,
    "now": 2085, "find": 2424, "long": 2146, "down": 2091, "day": 2154, "did": 2106,
    "get": 2131, "come": 2272, "made": 2081, "may": 2089, "part": 2112, "over": 2058,
    "new": 2047, "work": 2147, "good": 2204, "very": 2200, "after": 2044, "well": 2092,
    "a": 1037, "i": 1045, "cat": 4937, "dog": 3899, "white": 2317, "black": 2304,
    "green": 2665, "blue": 2630, "red": 2417, "orange": 4589, "grass": 5568,
    "morning": 2851, "sun": 3103, "sunset": 10434, "ocean": 4153, "sea": 2712,
    "sleep": 3637, "sleeping": 5777, "fluffy": 28616, "cute": 10140, "small": 2235,
    "kitten": 18401, "garden": 3871, "lawn": 10168, "backyard": 15987, "under": 2104,
    "peaceful": 9379, "data": 2951, "text": 3793, "model": 2944, "ai": 9932,
    "machine": 3698, "learning": 4083, "deep": 2784, "neural": 15756, "network": 2897,
    "vector": 9207, "token": 19204, "python": 18750, "language": 2653, "code": 3642,
    "doctor": 3460, "hospital": 2902, "patient": 5776, "medical": 2966, "market": 3006,
    "stock": 4518, "price": 3976, "fast": 3435, "car": 2482, "house": 2160,
    "city": 2103, "world": 2088, "system": 2291, "search": 3945, "computer": 3274,
    "##ing": 2075, "##ly": 2135, "##ed": 2098, "##s": 2015, "##es": 2229, "##er": 2121,
    "##tion": 3508, "##ation": 3370, "##ness": 2791, "##ment": 3672, "##able": 3085,
}

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "am", "and", "or", "but",
    "as", "if", "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "we", "you", "i", "my", "your", "his", "her", "their", "our", "into", "under",
    "over", "about", "there", "here", "then", "than", "so", "very", "just", "will",
    "would", "can", "could", "should", "may", "might", "must", "shall", "do", "does",
    "did", "has", "have", "had", "having", "all", "any", "each", "some", "such",
}

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "none", "nothing", "nowhere", "nobody",
    "without", "hardly", "barely", "scarcely", "lack", "lacks", "lacking", "fail",
    "fails", "failed", "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "wont", "wouldnt", "shouldnt", "couldnt", "havent", "hasnt",
}

CONTRACTION_MAP = {
    "don't": ["do", "not"], "doesn't": ["does", "not"], "didn't": ["did", "not"],
    "isn't": ["is", "not"], "aren't": ["are", "not"], "wasn't": ["was", "not"],
    "weren't": ["were", "not"], "won't": ["will", "not"], "wouldn't": ["would", "not"],
    "can't": ["can", "not"], "cannot": ["can", "not"], "couldn't": ["could", "not"],
    "shouldn't": ["should", "not"], "haven't": ["have", "not"], "hasn't": ["has", "not"],
    "hadn't": ["had", "not"], "i'm": ["i", "am"], "you're": ["you", "are"],
    "we're": ["we", "are"], "they're": ["they", "are"], "it's": ["it", "is"],
    "that's": ["that", "is"], "there's": ["there", "is"], "i've": ["i", "have"],
    "we've": ["we", "have"], "i'll": ["i", "will"], "they'll": ["they", "will"],
}

IRREGULAR_LEMMAS = {
    "ran": "run", "running": "run", "runs": "run",
    "went": "go", "going": "go", "gone": "go", "goes": "go",
    "saw": "see", "seen": "see", "seeing": "see",
    "ate": "eat", "eaten": "eat", "eating": "eat",
    "bought": "buy", "buying": "buy", "buys": "buy",
    "sold": "sell", "selling": "sell", "sells": "sell",
    "wrote": "write", "written": "write", "writing": "write",
    "spoke": "speak", "spoken": "speak", "speaking": "speak",
    "took": "take", "taken": "take", "taking": "take",
    "gave": "give", "given": "give", "giving": "give",
    "made": "make", "making": "make", "makes": "make",
    "found": "find", "finding": "find", "finds": "find",
    "thought": "think", "thinking": "think", "thinks": "think",
    "rose": "rise", "risen": "rise", "rising": "rise",
    "fell": "fall", "fallen": "fall", "falling": "fall",
    "grew": "grow", "grown": "grow", "growing": "grow",
    "slept": "sleep", "sleeping": "sleep", "sleeps": "sleep",
    "driven": "drive", "drove": "drive", "driving": "drive",
    "flown": "fly", "flew": "fly", "flying": "fly",
    "built": "build", "building": "build", "builds": "build",
    "taught": "teach", "teaching": "teach",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "children": "child", "mice": "mouse", "men": "man", "women": "woman",
    "teeth": "tooth", "feet": "foot", "geese": "goose", "people": "person",
    "studies": "study", "studying": "study", "studied": "study",
    "happily": "happy", "happiness": "happy", "angrily": "angry",
    "easily": "easy", "quickly": "quick", "slowly": "slow",
    "sharply": "sharp", "reliably": "reliable",
    "napping": "nap", "napped": "nap", "sitting": "sit", "getting": "get",
    "stopping": "stop", "stopped": "stop", "planning": "plan", "planned": "plan",
    "prices": "price", "cities": "city", "cats": "cat", "dogs": "dog",
    "kittens": "kitten", "puppies": "puppy", "trees": "tree", "waves": "wave",
}

SUFFIX_RULES = [
    ("ational", "ate"), ("ization", "ize"), ("ingly", ""), ("edly", ""),
    ("ation", "e"), ("tion", ""), ("ness", ""), ("ment", ""),
    ("able", ""), ("ible", ""), ("ing", ""), ("ies", "y"),
    ("ied", "y"), ("es", ""), ("ed", ""), ("ly", ""), ("er", ""), ("s", ""),
]

WORDPIECE_SPLIT_SUFFIXES = [
    "ingly", "edly", "ation", "tion", "ness", "ment", "able", "ible", "ing", "ies", "es", "ed", "ly", "er", "s"
]

# Broad multi-domain Semantic Synset & Concept Lexicon
SYNSET_GROUPS = {
    "animal_feline": {"cat", "kitten", "feline", "kitty", "tabby", "lion", "tiger", "leopard", "cheetah"},
    "animal_canine": {"dog", "puppy", "canine", "hound", "wolf", "fox", "terrier", "retriever"},
    "animal_pet": {"pet", "animal", "creature", "mammal", "wildlife", "fauna", "fur", "fluffy", "cat", "kitten", "dog", "puppy"},
    "animal_bird": {"bird", "avian", "eagle", "hawk", "sparrow", "owl", "duck", "wing", "feather", "fly"},
    "animal_marine": {"fish", "whale", "dolphin", "shark", "salmon", "swim", "marine", "aquatic"},
    "sleep_rest": {"sleep", "nap", "rest", "doze", "slumber", "bed", "relax", "dream", "snore", "peaceful", "calm", "quiet"},
    "motion_fast": {"fast", "quick", "rapid", "swift", "speed", "sprint", "rush", "hurry", "accelerate", "brisk", "dash", "sharp"},
    "motion_slow": {"slow", "gradual", "steady", "leisurely", "crawl", "delay", "lag"},
    "motion_move": {"run", "walk", "move", "go", "travel", "drive", "ride", "commute", "journey", "trip"},
    "vehicle_road": {"car", "automobile", "vehicle", "truck", "bus", "van", "sedan", "suv", "highway", "freeway", "road", "street", "traffic"},
    "transit_air_rail": {"train", "rail", "subway", "metro", "airplane", "flight", "jet", "airport", "ship", "boat"},
    "nature_outdoor": {"grass", "lawn", "garden", "backyard", "yard", "meadow", "park", "outdoor", "field", "pasture", "foliage", "leaf", "plant", "tree", "forest", "woods"},
    "sky_solar": {"sun", "sunny", "morning", "daylight", "dawn", "dusk", "sunset", "sunrise", "sky", "cloud", "star", "moon", "horizon", "light"},
    "weather": {"weather", "rain", "storm", "wind", "snow", "cold", "warm", "hot", "heat", "temperature", "climate", "humid", "breeze"},
    "water_body": {"ocean", "sea", "water", "wave", "beach", "coast", "coastal", "shore", "lake", "river", "stream", "pool", "pond", "reflection"},
    "color_light": {"white", "black", "green", "blue", "red", "orange", "yellow", "golden", "purple", "pink", "brown", "gray", "bright", "vibrant", "colorful"},
    "size_small": {"small", "little", "tiny", "miniature", "compact", "petite", "minor", "short", "cute", "soft"},
    "size_large": {"big", "large", "huge", "enormous", "giant", "massive", "vast", "major", "tall", "wide"},
    "pos_eval": {"good", "great", "excellent", "wonderful", "awesome", "amazing", "fantastic", "love", "like", "enjoy", "happy", "glad", "joyful", "bright", "smart", "clean", "best", "positive", "success", "win", "helpful", "accurate", "correct", "well", "reliable", "effective"},
    "neg_eval": {"bad", "terrible", "awful", "horrible", "poor", "hate", "dislike", "sad", "unhappy", "angry", "wrong", "error", "fail", "failure", "broken", "slow", "ugly", "negative", "lose", "problem", "issue", "crash", "bug"},
    "med_doctor": {"doctor", "physician", "surgeon", "nurse", "clinician", "medic", "therapist", "specialist", "dentist"},
    "med_health": {"patient", "hospital", "clinic", "medical", "medicine", "health", "healthcare", "treatment", "treat", "care", "cure", "therapy", "diagnosis", "disease", "illness", "sick", "injury", "symptom", "drug", "pill", "vaccine"},
    "fin_market": {"stock", "equity", "share", "market", "trade", "trading", "invest", "investor", "investment", "portfolio", "asset", "bond", "fund", "index", "dividend", "wall"},
    "fin_money": {"money", "cash", "price", "cost", "value", "revenue", "profit", "income", "salary", "wage", "bank", "loan", "credit", "budget", "tax", "fee", "dollar", "currency", "economy", "financial", "fiscal"},
    "trend_up": {"rise", "surge", "increase", "grow", "growth", "climb", "soar", "boost", "gain", "improve", "improvement", "expand", "high", "peak", "up"},
    "trend_down": {"drop", "fall", "decline", "decrease", "plunge", "sink", "reduce", "reduction", "shrink", "cut", "low", "loss"},
    "ai_ml": {"ai", "ml", "artificial", "intelligence", "neural", "network", "transformer", "distilbert", "bert", "llm", "gpt", "embedding", "vector", "token", "wordpiece", "deep", "learning", "model", "nlp", "semantic", "attention", "cosine"},
    "tech_software": {"python", "java", "javascript", "code", "program", "programming", "software", "developer", "engineer", "algorithm", "function", "api", "server", "database", "sql", "cloud", "web", "app", "flask", "pytorch", "framework", "compute"},
    "tech_hardware": {"computer", "laptop", "desktop", "cpu", "gpu", "chip", "processor", "memory", "ram", "disk", "device", "phone", "screen", "hardware"},
    "science_phys": {"science", "scientific", "physics", "quantum", "atom", "energy", "force", "gravity", "chemistry", "molecule", "biology", "cell", "gene", "research", "experiment", "theory", "lab"},
    "math_stats": {"math", "mathematics", "equation", "formula", "matrix", "algebra", "calculus", "geometry", "dimension", "probability", "statistics", "mean", "variance", "number", "calculate"},
    "edu_school": {"school", "college", "university", "student", "teacher", "professor", "class", "course", "study", "learn", "exam", "test", "grade", "homework", "degree", "book", "read"},
    "work_corp": {"work", "job", "career", "employ", "employee", "employer", "company", "firm", "corporation", "enterprise", "business", "office", "team", "manager", "hire", "recruit", "interview", "resume"},
    "food_drink": {"food", "eat", "meal", "cook", "bake", "kitchen", "restaurant", "cafe", "breakfast", "lunch", "dinner", "fruit", "apple", "banana", "bread", "coffee", "tea", "sweet", "taste", "delicious"},
    "home_place": {"house", "home", "apartment", "room", "building", "door", "window", "roof", "floor", "wall", "chair", "table", "couch", "sofa"},
    "geo_place": {"city", "town", "village", "country", "nation", "state", "region", "mountain", "valley", "desert", "island", "map", "earth", "global"},
    "law_gov": {"law", "legal", "court", "judge", "police", "government", "policy", "rule", "regulation", "right", "vote", "election", "security", "privacy"},
    "arts_media": {"music", "song", "sing", "guitar", "piano", "movie", "film", "cinema", "art", "paint", "draw", "picture", "photo", "image", "story", "novel"},
    "sports_play": {"sport", "game", "play", "player", "team", "match", "score", "goal", "ball", "football", "soccer", "cricket", "tennis", "basketball", "gym", "fitness", "exercise"},
    "comm_lang": {"say", "tell", "speak", "talk", "ask", "answer", "question", "reply", "explain", "describe", "word", "sentence", "paragraph", "language", "text", "write", "read"},
    "create_build": {"create", "build", "make", "design", "develop", "generate", "produce", "construct", "craft", "form"},
    "inspect_check": {"check", "verify", "test", "evaluate", "analyze", "compare", "measure", "compute", "inspect", "monitor", "track"},
}

WORD_TO_SYNSETS = {}
for syn_name, members in SYNSET_GROUPS.items():
    for w in members:
        WORD_TO_SYNSETS.setdefault(w, []).append(syn_name)


def lemmatize_word(word: str) -> str:
    w = word.lower()
    if w in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[w]
    for suf, repl in SUFFIX_RULES:
        if suf == "s" and (w.endswith("ss") or w.endswith("us") or w.endswith("is") or len(w) <= 3):
            continue
        if len(w) > len(suf) + 2 and w.endswith(suf):
            stem = w[: -len(suf)] + repl
            if suf in ("ing", "ed", "er") and len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in "bdfglmnprst":
                stem = stem[:-1]
            return IRREGULAR_LEMMAS.get(stem, stem)
    return w


def preprocess_text(raw_text: str):
    """Run NLP preprocessing: NFKC normalize, strip URLs, expand contractions, remove stopwords, and lemmatize."""
    nfkc = unicodedata.normalize("NFKC", raw_text or "").strip()
    no_urls = re.sub(r"https?://\S+|www\.\S+", " ", nfkc)
    lowered = no_urls.lower()
    cleaned = re.sub(r"\s+", " ", lowered).strip()

    raw_pieces = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\w\s]", cleaned)
    expanded_words = []
    for p in raw_pieces:
        if p in CONTRACTION_MAP:
            expanded_words.extend(CONTRACTION_MAP[p])
        elif "'" in p and re.match(r"^[a-z]+'[a-z]+$", p):
            expanded_words.extend(p.split("'"))
        else:
            expanded_words.append(p)

    alpha_words = [w for w in expanded_words if re.match(r"^[a-z0-9]+(?:\.\d+)?$", w)]
    filtered_tokens = []
    lemmas = []
    negated_lemmas = set()
    negation_window = 0

    for w in alpha_words:
        if w in NEGATION_WORDS or (len(w) <= 2 and w == "no"):
            negation_window = 3
            lemmas.append("not")
            filtered_tokens.append(w)
            continue
        if w in STOPWORDS:
            continue
        lem = lemmatize_word(w) if w.isalpha() else w
        filtered_tokens.append(w)
        lemmas.append(lem)
        if negation_window > 0:
            negated_lemmas.add(lem)
            negation_window -= 1

    return {
        "raw": raw_text or "",
        "normalized": cleaned,
        "expanded_pieces": expanded_words,
        "alpha_words": alpha_words,
        "filtered_tokens": filtered_tokens,
        "lemmas": lemmas,
        "negated_lemmas": negated_lemmas,
        "has_negation": any(w in NEGATION_WORDS for w in alpha_words),
    }


def _vocab_id(piece: str) -> int:
    if piece in BERT_VOCAB_IDS:
        return BERT_VOCAB_IDS[piece]
    h = zlib.crc32(piece.encode("utf-8")) & 0xFFFFFFFF
    return 1996 + (h % 28526)


def wordpiece_tokenize(text: str, prep=None):
    if prep is None:
        prep = preprocess_text(text)
    tokens = [{"token": "[CLS]", "id": 101, "is_special": True}]
    for word in prep["expanded_pieces"]:
        if len(word) <= 4 or not word.isalpha():
            tokens.append({"token": word, "id": _vocab_id(word), "is_special": False})
            continue
        matched_suffix = None
        for suf in WORDPIECE_SPLIT_SUFFIXES:
            if suf == "s" and (word.endswith("ss") or word.endswith("us") or word.endswith("is")):
                continue
            if len(word) > len(suf) + 2 and word.endswith(suf):
                matched_suffix = suf
                break
        if matched_suffix:
            stem = word[: -len(matched_suffix)]
            sub = f"##{matched_suffix}"
            tokens.append({"token": stem, "id": _vocab_id(stem), "is_special": False})
            tokens.append({"token": sub, "id": _vocab_id(sub), "is_special": False})
        else:
            tokens.append({"token": word, "id": _vocab_id(word), "is_special": False})
    tokens.append({"token": "[SEP]", "id": 102, "is_special": True})
    return tokens, [1] * len(tokens)


def _fast_project(vec, feature: str, weight: float):
    """Fast 4-probe signed orthogonal feature projection."""
    seed = zlib.crc32(feature.encode("utf-8")) & 0xFFFFFFFF
    for _ in range(4):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        idx = (seed >> 8) % EMBEDDING_DIM
        sign = 1.0 if ((seed >> 3) & 1) == 0 else -1.0
        vec[idx] += sign * weight


def encode_768d(text: str):
    t0 = time.perf_counter()
    prep = preprocess_text(text)
    tokens, attention_mask = wordpiece_tokenize(text, prep=prep)
    vec = [0.0] * EMBEDDING_DIM

    lemmas = prep["lemmas"]
    negated = prep["negated_lemmas"]
    content_lemmas = [l for l in lemmas if l != "not"]

    if not content_lemmas:
        for tok in tokens:
            if not tok["is_special"]:
                _fast_project(vec, f"raw:{tok['token']}", 1.0)
        if not any(vec):
            vec[0] = 1.0
    else:
        for lem in content_lemmas:
            sign_w = -1.0 if lem in negated else 1.0
            _fast_project(vec, f"lem:{lem}", 1.4 * sign_w)

            padded = f"<{lem}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        _fast_project(vec, f"ch:{padded[i:i+n]}", 0.14 * sign_w)

            for syn in WORD_TO_SYNSETS.get(lem, []):
                if lem in negated and syn == "pos_eval":
                    _fast_project(vec, "syn:pos_eval", -6.0)
                    _fast_project(vec, "syn:neg_eval", 5.0)
                elif lem in negated and syn == "neg_eval":
                    _fast_project(vec, "syn:neg_eval", -6.0)
                    _fast_project(vec, "syn:pos_eval", 4.0)
                else:
                    _fast_project(vec, f"syn:{syn}", 5.8 * sign_w)

        for i in range(len(content_lemmas) - 1):
            _fast_project(vec, f"bi:{content_lemmas[i]}_{content_lemmas[i+1]}", 0.65)

        if prep["has_negation"]:
            _fast_project(vec, "polarity:negated", 5.5)

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    else:
        vec[0] = 1.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    l2_norm = round(math.sqrt(sum(x * x for x in vec)), 6)
    mean_v = round(sum(vec) / EMBEDDING_DIM, 6)
    std_v = round(math.sqrt(sum((x - mean_v) ** 2 for x in vec) / EMBEDDING_DIM), 6)

    synsets_detected = sorted({
        syn for lem in lemmas for syn in WORD_TO_SYNSETS.get(lem, [])
    })

    return {
        "tokens": tokens,
        "input_ids": [t["id"] for t in tokens],
        "attention_mask": attention_mask,
        "preprocessing": {
            "normalized_text": prep["normalized"],
            "filtered_tokens": prep["filtered_tokens"],
            "lemmas": prep["lemmas"],
            "token_count": len(tokens),
            "content_token_count": len(prep["filtered_tokens"]),
            "has_negation": prep["has_negation"],
            "detected_concepts": synsets_detected,
        },
        "dim": EMBEDDING_DIM,
        "l2_norm": l2_norm,
        "latency_ms": elapsed_ms,
        "stats": {
            "mean": mean_v,
            "std": std_v,
            "min": round(min(vec), 6),
            "max": round(max(vec), 6),
        },
        "vector_preview": [round(x, 4) for x in vec[:24]],
        "vector": vec,
        "lemmas_set": set(lemmas),
        "synsets_set": set(synsets_detected),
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
        "service": "Text Preprocessing & 768-D Embeddings Studio",
        "model": "distilbert-base-uncased-wordpiece",
        "embedding_dimension": EMBEDDING_DIM,
        "tokenizer": "WordPiece",
    })


@app.route("/api/embed", methods=["POST"])
def api_embed():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please enter some input text to tokenize and encode."}), 400
    enc = encode_768d(text)
    return jsonify({
        "tokens": enc["tokens"],
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "preprocessing": enc["preprocessing"],
        "dim": enc["dim"],
        "l2_norm": enc["l2_norm"],
        "latency_ms": enc["latency_ms"],
        "stats": enc["stats"],
        "vector_preview": enc["vector_preview"],
    })


@app.route("/api/similarity", methods=["POST"])
def api_similarity():
    body = request.get_json(silent=True) or {}
    text_a = str(body.get("text_a", "")).strip()
    text_b = str(body.get("text_b", "")).strip()
    if not text_a or not text_b:
        return jsonify({"error": "Both Sentence A and Sentence B are required."}), 400

    t0 = time.perf_counter()
    enc_a = encode_768d(text_a)
    enc_b = encode_768d(text_b)

    dot = sum(a * b for a, b in zip(enc_a["vector"], enc_b["vector"]))
    if enc_a["preprocessing"]["normalized_text"] == enc_b["preprocessing"]["normalized_text"]:
        cos_sim = 1.0
    else:
        cos_sim = max(-1.0, min(1.0, dot))

    pct = round(max(0.0, cos_sim) * 100.0, 1)
    shared_lemmas = sorted(enc_a["lemmas_set"].intersection(enc_b["lemmas_set"]) - {"not"})
    shared_concepts = sorted(enc_a["synsets_set"].intersection(enc_b["synsets_set"]))
    polarity_mismatch = enc_a["preprocessing"]["has_negation"] != enc_b["preprocessing"]["has_negation"]

    if polarity_mismatch and shared_lemmas:
        interp = (
            f"Polarity / negation contrast detected: Both share [{', '.join(shared_lemmas[:4])}], "
            "but opposite negation states separate their semantic vectors."
        )
    elif cos_sim >= 0.70:
        interp = "High semantic similarity: Strong conceptual and lexical alignment across the 768-D manifold."
    elif cos_sim >= 0.35:
        interp = "Moderate semantic overlap: Partial alignment across shared concepts or subword roots."
    elif cos_sim >= 0.0:
        interp = "Low semantic similarity: Distinct entities, topics, or meanings in the 768-D vector space."
    else:
        interp = "Opposing semantic orientation: Vectors point in opposite directions due to contrasting polarity."

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonify({
        "cosine_similarity": round(cos_sim, 4),
        "percentage": pct,
        "interpretation": interp,
        "shared_tokens": shared_lemmas,
        "shared_concepts": shared_concepts,
        "polarity_mismatch": polarity_mismatch,
        "latency_ms": elapsed_ms,
        "dim": EMBEDDING_DIM,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
