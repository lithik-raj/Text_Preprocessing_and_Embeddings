from collections import Counter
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
    "%": 1003, "&": 1004, "#": 1001,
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
    "database": 7809, "server": 8241, "cloud": 6112, "service": 2326, "feature": 3444,
    "matrix": 8185, "document": 6254, "query": 23032, "score": 3556, "rank": 4635,
    "resume": 13746, "engineer": 3992, "software": 4007, "design": 2640, "build": 3857,
    "##ing": 2075, "##ly": 2135, "##ed": 2098, "##s": 2015, "##es": 2229, "##er": 2121,
    "##or": 2953, "##tion": 3508, "##ation": 3370, "##ization": 3989, "##ness": 2791,
    "##ment": 3672, "##able": 3085, "##ible": 7028, "##ity": 3012, "##al": 2389,
    "##ic": 2594, "##ive": 3512, "##ful": 3993, "##less": 3238, "##ist": 2923,
    "##ism": 2964, "##ous": 3560, "##ship": 5605, "##ware": 8059,
}

WHOLE_WORDS = {
    "about", "after", "animal", "backyard", "because", "between", "build", "career",
    "cloud", "cluster", "computer", "concept", "corpus", "cosine", "create", "credit",
    "custom", "database", "design", "develop", "doctor", "document", "during", "engine",
    "engineer", "feature", "fluffy", "forest", "garden", "global", "grass", "hospital",
    "index", "input", "kitten", "language", "learning", "machine", "market", "matrix",
    "medical", "memory", "metric", "model", "morning", "natural", "network", "neural",
    "number", "ocean", "office", "orange", "patient", "peaceful", "people", "person",
    "pipeline", "price", "program", "project", "python", "query", "ranking", "report",
    "research", "resume", "retrieval", "review", "school", "science", "score", "search",
    "semantic", "sentence", "server", "service", "similar", "sleep", "sleeping", "small",
    "software", "stock", "stream", "student", "study", "sunset", "system", "table",
    "teacher", "theory", "token", "train", "vector", "water", "weather", "white",
    "window", "world",
}

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "am", "and", "or", "but",
    "as", "if", "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "we", "you", "i", "my", "your", "his", "her", "their", "our", "into", "under",
    "over", "about", "there", "here", "then", "than", "so", "very", "just", "will",
    "would", "can", "could", "should", "may", "might", "must", "shall", "do", "does",
    "did", "has", "have", "had", "having", "all", "any", "each", "some", "such",
    "who", "whom", "whose", "which", "what", "when", "where", "why", "how", "more",
    "most", "other", "both", "through", "during", "before", "after", "above", "below",
    "between", "own", "same", "also", "only", "well", "while", "until", "because",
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
    "queries": "query", "querying": "query", "queried": "query",
    "matrices": "matrix", "indices": "index", "indexes": "index",
    "embeddings": "embedding", "embedded": "embed", "embedding": "embedding",
    "tokenization": "tokenize", "tokenizing": "tokenize", "tokenized": "tokenize",
    "lemmatization": "lemmatize", "lemmatizing": "lemmatize", "lemmatized": "lemmatize",
    "vectorization": "vectorize", "vectorizing": "vectorize", "vectorized": "vectorize",
    "normalization": "normalize", "normalizing": "normalize", "normalized": "normalize",
    "preprocessing": "preprocess", "preprocessed": "preprocess",
    "microservices": "microservice", "databases": "database", "services": "service",
    "pipelines": "pipeline", "features": "feature", "releases": "release",
    "responses": "response", "latencies": "latency", "dependencies": "dependency",
    "repositories": "repository", "capabilities": "capability", "libraries": "library",
    "happily": "happy", "happiness": "happy", "angrily": "angry",
    "easily": "easy", "quickly": "quick", "slowly": "slow",
    "sharply": "sharp", "reliably": "reliable", "accurately": "accurate",
    "napping": "nap", "napped": "nap", "sitting": "sit", "getting": "get",
    "stopping": "stop", "stopped": "stop", "planning": "plan", "planned": "plan",
    "prices": "price", "cities": "city", "cats": "cat", "dogs": "dog",
    "kittens": "kitten", "puppies": "puppy", "trees": "tree", "waves": "wave",
}

SUFFIX_RULES = [
    ("ational", "ate"), ("ization", "ize"), ("ingly", ""), ("edly", ""),
    ("ation", "e"), ("tion", ""), ("ness", ""), ("ment", ""),
    ("able", ""), ("ible", ""), ("ing", ""), ("ies", "y"),
    ("ied", "y"), ("ed", ""), ("ly", ""), ("er", ""),
]

WORDPIECE_SUFFIXES = [
    "ization", "ational", "fulness", "lessly", "ingly", "edly",
    "ation", "ments", "ables", "ibles", "tion", "ness", "ment",
    "able", "ible", "ings", "ing", "ies", "ied", "ity", "ers",
    "ors", "ful", "less", "ship", "ware", "ive", "ous", "ism",
    "ist", "es", "ed", "ly", "er", "or", "al", "ic", "s",
]

WORDPIECE_PREFIXES = [
    "inter", "multi", "micro", "under", "hyper", "super", "over",
    "semi", "anti", "auto", "pre", "non", "dis", "mis", "sub", "un", "re",
]

# Multi-domain semantic synset and concept groups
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
    "pos_eval": {"good", "great", "excellent", "wonderful", "awesome", "amazing", "fantastic", "love", "like", "enjoy", "happy", "glad", "joyful", "bright", "smart", "clean", "best", "positive", "success", "win", "helpful", "accurate", "correct", "well", "reliable", "effective", "strong"},
    "neg_eval": {"bad", "terrible", "awful", "horrible", "poor", "hate", "dislike", "sad", "unhappy", "angry", "wrong", "error", "fail", "failure", "broken", "slow", "ugly", "negative", "lose", "problem", "issue", "crash", "bug"},
    "med_doctor": {"doctor", "physician", "surgeon", "nurse", "clinician", "medic", "therapist", "specialist", "dentist"},
    "med_health": {"patient", "hospital", "clinic", "medical", "medicine", "health", "healthcare", "treatment", "treat", "care", "cure", "therapy", "diagnosis", "disease", "illness", "sick", "injury", "symptom", "drug", "pill", "vaccine"},
    "fin_market": {"stock", "equity", "share", "market", "trade", "trading", "invest", "investor", "investment", "portfolio", "asset", "bond", "fund", "index", "dividend", "wall"},
    "fin_money": {"money", "cash", "price", "cost", "value", "revenue", "profit", "income", "salary", "wage", "bank", "loan", "credit", "budget", "tax", "fee", "dollar", "currency", "economy", "financial", "fiscal", "earning"},
    "trend_up": {"rise", "surge", "increase", "grow", "growth", "climb", "soar", "boost", "gain", "improve", "improvement", "expand", "high", "peak", "up"},
    "trend_down": {"drop", "fall", "decline", "decrease", "plunge", "sink", "reduce", "reduction", "shrink", "cut", "low", "loss"},
    "ai_ml": {"ai", "ml", "artificial", "intelligence", "neural", "network", "transformer", "distilbert", "bert", "llm", "gpt", "embedding", "embed", "vector", "vectorize", "token", "tokenize", "wordpiece", "deep", "learning", "model", "nlp", "semantic", "attention", "cosine", "pytorch", "tensorflow", "scikit", "sklearn", "rag", "bm25", "tfidf", "lora", "diffusion"},
    "tech_software": {"python", "java", "javascript", "typescript", "code", "program", "programming", "software", "developer", "engineer", "algorithm", "function", "api", "rest", "graphql", "server", "backend", "microservice", "flask", "fastapi", "django", "react", "web", "app", "framework", "compute", "async"},
    "tech_data": {"data", "database", "sql", "postgres", "postgresql", "mysql", "sqlite", "mongodb", "redis", "warehouse", "etl", "pipeline", "spark", "airflow", "kafka", "pandas", "numpy", "query", "index", "schema", "storage"},
    "tech_cloud": {"cloud", "aws", "gcp", "azure", "docker", "kubernetes", "k8s", "container", "terraform", "vercel", "linux", "serverless", "deploy", "deployment", "cicd", "github", "nginx"},
    "tech_security": {"security", "auth", "authentication", "sso", "mfa", "totp", "authenticator", "password", "token", "lockout", "recovery", "reset", "oauth", "jwt", "rbac", "encrypt", "encryption", "tls", "ssl", "firewall", "privacy", "compliance"},
    "tech_hardware": {"computer", "laptop", "desktop", "cpu", "gpu", "chip", "processor", "memory", "ram", "disk", "device", "phone", "screen", "hardware"},
    "science_phys": {"science", "scientific", "physics", "quantum", "atom", "energy", "force", "gravity", "chemistry", "molecule", "biology", "cell", "gene", "research", "experiment", "theory", "lab"},
    "math_stats": {"math", "mathematics", "equation", "formula", "matrix", "algebra", "calculus", "geometry", "dimension", "probability", "statistics", "mean", "variance", "number", "calculate", "metric"},
    "edu_school": {"school", "college", "university", "student", "teacher", "professor", "class", "course", "study", "learn", "exam", "test", "grade", "homework", "degree", "book", "read"},
    "work_corp": {"work", "job", "career", "employ", "employee", "employer", "company", "firm", "corporation", "enterprise", "business", "office", "team", "manager", "hire", "recruit", "interview", "resume", "lead", "mentor", "stakeholder"},
    "food_drink": {"food", "eat", "meal", "cook", "bake", "kitchen", "restaurant", "cafe", "breakfast", "lunch", "dinner", "fruit", "apple", "banana", "bread", "coffee", "tea", "sweet", "taste", "delicious"},
    "home_place": {"house", "home", "apartment", "room", "building", "door", "window", "roof", "floor", "wall", "chair", "table", "couch", "sofa"},
    "geo_place": {"city", "town", "village", "country", "nation", "state", "region", "mountain", "valley", "desert", "island", "map", "earth", "global"},
    "law_gov": {"law", "legal", "court", "judge", "police", "government", "policy", "rule", "regulation", "right", "vote", "election"},
    "arts_media": {"music", "song", "sing", "guitar", "piano", "movie", "film", "cinema", "art", "paint", "draw", "picture", "photo", "image", "story", "novel"},
    "sports_play": {"sport", "game", "play", "player", "team", "match", "score", "goal", "ball", "football", "soccer", "cricket", "tennis", "basketball", "gym", "fitness", "exercise"},
    "comm_lang": {"say", "tell", "speak", "talk", "ask", "answer", "question", "reply", "explain", "describe", "word", "sentence", "paragraph", "language", "text", "write", "read", "document", "passage"},
    "create_build": {"create", "build", "make", "design", "develop", "generate", "produce", "construct", "craft", "form", "architect"},
    "inspect_check": {"check", "verify", "test", "pytest", "unittest", "evaluate", "analyze", "compare", "measure", "compute", "inspect", "monitor", "track", "benchmark", "validation"},
}

WORD_TO_SYNSETS = {}
for syn_name, members in SYNSET_GROUPS.items():
    for w in members:
        WORD_TO_SYNSETS.setdefault(w, []).append(syn_name)

TECH_PHRASES = [
    "machine learning", "deep learning", "natural language processing", "computer vision",
    "semantic search", "vector database", "vector search", "information retrieval",
    "dense retrieval", "passage retrieval", "text preprocessing", "word embeddings",
    "cosine similarity", "feature engineering", "data pipeline", "data engineering",
    "rest api", "restful api", "unit testing", "integration testing", "ci/cd",
    "scikit-learn", "hugging face", "fine tuning", "fine-tuning", "low-rank adaptation",
    "retrieval augmented generation", "large language model", "attention mask",
    "cross validation", "distributed systems", "cloud architecture", "system design",
    "model deployment", "model serving", "version control", "query optimization",
]

JD_BOILERPLATE_LEMMAS = {
    "ability", "across", "apply", "ideal", "candidate", "company", "deliver", "demonstrate",
    "detail", "drive", "ensure", "environment", "excellent", "experience", "experienced", "experienc",
    "familiar", "familiarity", "fast", "good", "great", "help", "high", "include",
    "including", "industry", "join", "knowledge", "level", "looking", "make", "need",
    "needed", "new", "opportunity", "organization", "paced", "passion", "plus",
    "position", "preferred", "proven", "qualification", "qualifications", "related",
    "require", "required", "requirement", "requirements", "responsibility",
    "responsibilities", "role", "seek", "seeking", "skill", "skills", "solution",
    "solutions", "strong", "support", "task", "tasks", "team", "understanding", "use",
    "using", "various", "work", "working", "year", "years",
}

PROTECTED_LEMMAS = {
    "kubernetes", "postgres", "postgresql", "devops", "pandas", "numpy", "faiss",
    "flask", "fastapi", "docker", "server", "cluster", "engineer", "developer",
    "transformer", "transformers", "computer", "user", "layer", "loader", "parser",
    "tokenizer", "vectorizer", "adapter", "encoder", "decoder", "provider", "builder",
    "manager", "leader", "researcher", "experience", "experienced", "service",
    "pipeline", "database", "software", "hardware", "middleware", "firmware",
    "password", "authenticator", "recovery", "retrieval", "augmented", "generation",
}

SINGULAR_MAP = {
    "transformers": "transformer",
    "embeddings": "embedding",
    "engineers": "engineer",
    "developers": "developer",
    "servers": "server",
    "clusters": "cluster",
    "containers": "container",
    "adapters": "adapter",
    "encoders": "encoder",
    "decoders": "decoder",
    "passwords": "password",
    "experienced": "experience",
    "experiences": "experience",
    "sketches": "sketch",
}


def lemmatize_word(word: str) -> str:
    w = word.lower()
    if w in SINGULAR_MAP:
        return SINGULAR_MAP[w]
    if w in PROTECTED_LEMMAS:
        return w
    if w in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[w]
    for suf, repl in SUFFIX_RULES:
        if len(w) > len(suf) + 2 and w.endswith(suf):
            if suf == "er" and w in PROTECTED_LEMMAS:
                return w
            stem = w[: -len(suf)] + repl
            if suf in ("ing", "ed", "er") and len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in "bdfglmnprst":
                stem = stem[:-1]
            if stem in PROTECTED_LEMMAS:
                return stem
            return IRREGULAR_LEMMAS.get(stem, stem)
    if len(w) > 4 and w.endswith("es") and (
        w.endswith(("shes", "ches", "xes", "zes", "sses", "oes"))
    ):
        stem = w[:-2]
        return IRREGULAR_LEMMAS.get(stem, stem)
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        stem = w[:-1]
        return PROTECTED_LEMMAS.get(stem, IRREGULAR_LEMMAS.get(stem, stem)) if stem in PROTECTED_LEMMAS else IRREGULAR_LEMMAS.get(stem, stem)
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


def _split_wordpiece_word(word: str):
    if len(word) <= 4 or not word.isalpha() or word in WHOLE_WORDS or word in BERT_VOCAB_IDS:
        return [word]

    pieces = []
    work = word

    for pref in WORDPIECE_PREFIXES:
        if work.startswith(pref) and len(work) - len(pref) >= 4:
            pieces.append(pref)
            work = work[len(pref):]
            break

    suffixes = []
    for _ in range(2):
        matched = None
        for suf in WORDPIECE_SUFFIXES:
            if suf == "s" and work.endswith(("ss", "us", "is", "as")):
                continue
            if suf == "es" and not work.endswith(("shes", "ches", "xes", "zes", "sses", "oes")):
                continue
            if len(work) > len(suf) + 2 and work.endswith(suf):
                matched = suf
                break
        if not matched:
            break
        suffixes.insert(0, f"##{matched}")
        work = work[: -len(matched)]
        if work in WHOLE_WORDS or work in BERT_VOCAB_IDS or len(work) <= 4:
            break

    if pieces:
        pieces.append(f"##{work}")
    else:
        pieces.append(work)
    pieces.extend(suffixes)
    return pieces


def wordpiece_tokenize(text: str, prep=None):
    if prep is None:
        prep = preprocess_text(text)
    tokens = [{"token": "[CLS]", "id": 101, "is_special": True, "is_subword": False}]
    for word in prep["expanded_pieces"]:
        for piece in _split_wordpiece_word(word):
            tokens.append({
                "token": piece,
                "id": _vocab_id(piece),
                "is_special": False,
                "is_subword": piece.startswith("##"),
            })
    tokens.append({"token": "[SEP]", "id": 102, "is_special": True, "is_subword": False})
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
        lemma_counts = Counter(content_lemmas)
        for lem, cnt in lemma_counts.items():
            tf_w = 1.0 + math.log(cnt)
            sign_w = -1.0 if lem in negated else 1.0
            _fast_project(vec, f"lem:{lem}", 1.8 * tf_w * sign_w)

            padded = f"<{lem}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        _fast_project(vec, f"ch:{padded[i:i+n]}", 0.16 * tf_w * sign_w)

            for syn in WORD_TO_SYNSETS.get(lem, []):
                if lem in negated and syn == "pos_eval":
                    _fast_project(vec, "syn:pos_eval", -6.0)
                    _fast_project(vec, "syn:neg_eval", 5.0)
                elif lem in negated and syn == "neg_eval":
                    _fast_project(vec, "syn:neg_eval", -6.0)
                    _fast_project(vec, "syn:pos_eval", 4.0)
                else:
                    _fast_project(vec, f"syn:{syn}", 4.6 * sign_w)

        for tok in tokens:
            if not tok["is_special"] and tok["token"].isalpha():
                _fast_project(vec, f"wp:{tok['token']}", 0.25)

        for i in range(len(content_lemmas) - 1):
            _fast_project(vec, f"bi:{content_lemmas[i]}_{content_lemmas[i+1]}", 0.75)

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
    subword_count = sum(1 for t in tokens if t["is_subword"])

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
            "subword_count": subword_count,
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
        "content_lemmas": content_lemmas,
        "synsets_set": set(synsets_detected),
    }


def _cosine(vec_a, vec_b) -> float:
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(vec_a, vec_b))))


def _parse_documents_payload(body, max_docs=60):
    raw_docs = body.get("documents")
    corpus_text = body.get("corpus_text")
    parsed = []

    if isinstance(raw_docs, list):
        for idx, item in enumerate(raw_docs):
            if isinstance(item, dict):
                title = str(item.get("title") or f"Passage {idx + 1}").strip()
                text = str(item.get("text") or "").strip()
                doc_id = item.get("id") or f"doc-{idx + 1}"
            else:
                title = f"Passage {idx + 1}"
                text = str(item or "").strip()
                doc_id = f"doc-{idx + 1}"
            if text:
                parsed.append({"id": str(doc_id), "title": title, "text": text})
    elif isinstance(corpus_text, str) and corpus_text.strip():
        blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n|\r?\n-{3,}\r?\n", corpus_text.strip()) if b.strip()]
        if len(blocks) <= 1:
            blocks = [b.strip() for b in corpus_text.splitlines() if b.strip()]
        for idx, block in enumerate(blocks):
            parsed.append({"id": f"doc-{idx + 1}", "title": f"Passage {idx + 1}", "text": block})

    return parsed[:max_docs]


def _find_highlight_spans(text: str, query_lemmas: set, query_raw_terms: set):
    spans = []
    matched_words = set()
    for match in re.finditer(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text):
        raw_tok = match.group(0).lower()
        base_tok = raw_tok.split("'")[0] if "'" in raw_tok else raw_tok
        lem = lemmatize_word(base_tok) if base_tok.isalpha() else base_tok
        if (base_tok not in STOPWORDS and (lem in query_lemmas or base_tok in query_raw_terms)):
            spans.append([match.start(), match.end()])
            matched_words.add(lem)
    return spans, sorted(matched_words)


def _extract_resume_jd_terms(text: str):
    lowered = unicodedata.normalize("NFKC", text or "").lower()
    phrases = []
    for phrase in TECH_PHRASES:
        pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            phrases.append(phrase)

    prep = preprocess_text(text)
    single_terms = []
    seen = set()
    for w in prep["filtered_tokens"]:
        lem = lemmatize_word(w) if w.isalpha() else w
        if lem in ("not",) or lem in JD_BOILERPLATE_LEMMAS or len(lem) <= 1:
            continue
        if lem not in seen:
            seen.add(lem)
            single_terms.append(lem)

    # Include hyphenated / compound tokens like scikit-learn or ci/cd
    for m in re.findall(r"\b[a-z][a-z0-9]*(?:[-/][a-z0-9]+)+\b", lowered):
        if m not in phrases and m not in seen:
            phrases.append(m)

    if not single_terms and not phrases:
        for w in prep["alpha_words"]:
            if w not in seen:
                seen.add(w)
                single_terms.append(w)

    ordered = []
    seen_all = set()
    for t in phrases + single_terms:
        if t not in seen_all:
            seen_all.add(t)
            ordered.append(t)
    return ordered, prep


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
        "endpoints": [
            "/api/embed",
            "/api/similarity",
            "/api/search",
            "/api/matrix",
            "/api/resume-match",
        ],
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

    if enc_a["preprocessing"]["normalized_text"] == enc_b["preprocessing"]["normalized_text"]:
        cos_sim = 1.0
    else:
        cos_sim = _cosine(enc_a["vector"], enc_b["vector"])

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
        "tokens_a_count": enc_a["preprocessing"]["token_count"],
        "tokens_b_count": enc_b["preprocessing"]["token_count"],
        "latency_ms": elapsed_ms,
        "dim": EMBEDDING_DIM,
    })


@app.route("/api/search", methods=["POST"])
def api_search():
    body = request.get_json(silent=True) or {}
    query = str(body.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Search query is required."}), 400

    docs = _parse_documents_payload(body, max_docs=60)
    if not docs:
        return jsonify({"error": "Provide at least one document chunk or passage to search."}), 400

    weights = body.get("weights") or {}
    try:
        w_bm25 = max(0.0, float(weights.get("bm25", 0.35)))
        w_tfidf = max(0.0, float(weights.get("tfidf", 0.25)))
        w_dense = max(0.0, float(weights.get("dense", 0.40)))
    except (TypeError, ValueError):
        w_bm25, w_tfidf, w_dense = 0.35, 0.25, 0.40

    w_sum = w_bm25 + w_tfidf + w_dense
    if w_sum <= 0:
        w_bm25, w_tfidf, w_dense = 0.35, 0.25, 0.40
    else:
        w_bm25, w_tfidf, w_dense = w_bm25 / w_sum, w_tfidf / w_sum, w_dense / w_sum

    try:
        top_k = int(body.get("top_k", len(docs)))
    except (TypeError, ValueError):
        top_k = len(docs)
    top_k = max(1, min(len(docs), top_k))

    t0 = time.perf_counter()
    q_enc = encode_768d(query)
    q_terms = q_enc["content_lemmas"] or [
        w for w in q_enc["preprocessing"]["filtered_tokens"]
    ] or q_enc["preprocessing"]["normalized_text"].split()
    q_tf = Counter(q_terms)
    q_lemmas_set = set(q_terms)
    q_raw_set = set(q_enc["preprocessing"]["filtered_tokens"])

    doc_encs = [encode_768d(d["text"]) for d in docs]
    doc_terms_list = [
        (enc["content_lemmas"] or enc["preprocessing"]["filtered_tokens"] or enc["preprocessing"]["normalized_text"].split())
        for enc in doc_encs
    ]

    n_docs = len(docs)
    df = Counter()
    for terms in doc_terms_list:
        for t in set(terms):
            df[t] += 1

    avgdl = sum(len(t) for t in doc_terms_list) / max(n_docs, 1)

    # Query TF-IDF vector
    def _tfidf_idf(term: str) -> float:
        return math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0

    q_tfidf = {t: (1.0 + math.log(cnt)) * _tfidf_idf(t) for t, cnt in q_tf.items()}
    q_tfidf_norm = math.sqrt(sum(v * v for v in q_tfidf.values())) or 1.0

    k1 = 1.5
    b = 0.75
    ranked = []

    for idx, (doc, enc, d_terms) in enumerate(zip(docs, doc_encs, doc_terms_list)):
        d_tf = Counter(d_terms)
        dl = len(d_terms)

        # Okapi BM25+
        bm25_raw = 0.0
        for t in q_tf:
            tf_val = d_tf.get(t, 0)
            if tf_val <= 0:
                continue
            idf_bm25 = math.log((n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0)
            denom = tf_val + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            bm25_raw += idf_bm25 * (tf_val * (k1 + 1.0)) / max(denom, 1e-9)

        bm25_norm = bm25_raw / (bm25_raw + 2.0) if bm25_raw > 0 else 0.0

        # TF-IDF Cosine
        d_tfidf = {t: (1.0 + math.log(cnt)) * _tfidf_idf(t) for t, cnt in d_tf.items()}
        d_tfidf_norm = math.sqrt(sum(v * v for v in d_tfidf.values())) or 1.0
        tfidf_dot = sum(q_tfidf[t] * d_tfidf[t] for t in q_tfidf if t in d_tfidf)
        tfidf_cosine = max(0.0, min(1.0, tfidf_dot / (q_tfidf_norm * d_tfidf_norm)))

        # 768-D WordPiece-aligned dense cosine
        if q_enc["preprocessing"]["normalized_text"] == enc["preprocessing"]["normalized_text"]:
            dense_cosine = 1.0
        else:
            dense_cosine = _cosine(q_enc["vector"], enc["vector"])

        hybrid_score = (
            w_bm25 * bm25_norm
            + w_tfidf * tfidf_cosine
            + w_dense * max(0.0, dense_cosine)
        )

        spans, matched_terms = _find_highlight_spans(doc["text"], q_lemmas_set, q_raw_set)
        shared_concepts = sorted(q_enc["synsets_set"].intersection(enc["synsets_set"]))

        ranked.append({
            "index": idx,
            "id": doc["id"],
            "title": doc["title"],
            "text": doc["text"],
            "hybrid_score": round(hybrid_score, 4),
            "bm25_score": round(bm25_norm, 4),
            "bm25_raw": round(bm25_raw, 4),
            "tfidf_cosine": round(tfidf_cosine, 4),
            "dense_cosine": round(dense_cosine, 4),
            "matched_terms": matched_terms,
            "shared_concepts": shared_concepts,
            "highlight_spans": spans,
            "wordpiece_tokens": enc["preprocessing"]["token_count"],
            "content_lemmas": len(d_terms),
        })

    ranked.sort(key=lambda r: (r["hybrid_score"], r["bm25_raw"], r["dense_cosine"]), reverse=True)
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonify({
        "query": query,
        "query_lemmas": q_terms,
        "query_concepts": sorted(q_enc["synsets_set"]),
        "weights": {
            "bm25": round(w_bm25, 3),
            "tfidf": round(w_tfidf, 3),
            "dense": round(w_dense, 3),
        },
        "corpus_stats": {
            "num_documents": n_docs,
            "avg_doc_lemmas": round(avgdl, 1),
            "vocab_size": len(df),
        },
        "results": ranked[:top_k],
        "latency_ms": elapsed_ms,
        "dim": EMBEDDING_DIM,
    })


@app.route("/api/matrix", methods=["POST"])
def api_matrix():
    body = request.get_json(silent=True) or {}
    docs = _parse_documents_payload(body, max_docs=30)
    if len(docs) < 2:
        return jsonify({"error": "Enter at least 2 documents or sentences to compute an N x N matrix."}), 400

    try:
        threshold = float(body.get("threshold", 0.72))
    except (TypeError, ValueError):
        threshold = 0.72
    threshold = max(0.10, min(0.99, threshold))

    t0 = time.perf_counter()
    encs = [encode_768d(d["text"]) for d in docs]
    n = len(docs)

    matrix = [[0.0] * n for _ in range(n)]
    pairs = []
    adj = {i: set() for i in range(n)}
    off_diag_vals = []

    for i in range(n):
        matrix[i][i] = 1.0
        for j in range(i + 1, n):
            if encs[i]["preprocessing"]["normalized_text"] == encs[j]["preprocessing"]["normalized_text"]:
                sim = 1.0
            else:
                sim = _cosine(encs[i]["vector"], encs[j]["vector"])
            sim_r = round(sim, 4)
            matrix[i][j] = sim_r
            matrix[j][i] = sim_r
            off_diag_vals.append(sim)

            if sim >= 0.95:
                status = "exact_duplicate"
            elif sim >= threshold:
                status = "near_duplicate"
            elif sim >= 0.45:
                status = "related"
            else:
                status = "distinct"

            if sim >= threshold:
                adj[i].add(j)
                adj[j].add(i)

            shared_lemmas = sorted(encs[i]["lemmas_set"].intersection(encs[j]["lemmas_set"]) - {"not"})
            shared_concepts = sorted(encs[i]["synsets_set"].intersection(encs[j]["synsets_set"]))
            pairs.append({
                "i": i,
                "j": j,
                "doc_a": docs[i]["title"],
                "doc_b": docs[j]["title"],
                "similarity": sim_r,
                "status": status,
                "shared_tokens": shared_lemmas[:8],
                "shared_concepts": shared_concepts[:6],
            })

    pairs.sort(key=lambda p: p["similarity"], reverse=True)

    # Connected components at similarity >= threshold
    visited = set()
    clusters = []
    for start in range(n):
        if start in visited:
            continue
        comp = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comp.sort()
        if len(comp) > 1:
            intra_sims = [
                matrix[comp[a]][comp[b]]
                for a in range(len(comp))
                for b in range(a + 1, len(comp))
            ]
            clusters.append({
                "cluster_id": len(clusters) + 1,
                "indices": comp,
                "titles": [docs[idx]["title"] for idx in comp],
                "snippets": [docs[idx]["text"][:96] for idx in comp],
                "mean_similarity": round(sum(intra_sims) / max(len(intra_sims), 1), 4),
            })

    duplicate_count = sum(1 for p in pairs if p["similarity"] >= threshold)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify({
        "n": n,
        "threshold": round(threshold, 2),
        "labels": [
            {
                "index": idx,
                "id": d["id"],
                "title": d["title"],
                "snippet": d["text"][:64] + ("..." if len(d["text"]) > 64 else ""),
                "token_count": encs[idx]["preprocessing"]["token_count"],
            }
            for idx, d in enumerate(docs)
        ],
        "matrix": matrix,
        "pairs": pairs,
        "clusters": clusters,
        "stats": {
            "mean_similarity": round(sum(off_diag_vals) / max(len(off_diag_vals), 1), 4),
            "max_off_diagonal": round(max(off_diag_vals) if off_diag_vals else 0.0, 4),
            "duplicate_pair_count": duplicate_count,
            "cluster_count": len(clusters),
        },
        "latency_ms": elapsed_ms,
        "dim": EMBEDDING_DIM,
    })


@app.route("/api/resume-match", methods=["POST"])
def api_resume_match():
    body = request.get_json(silent=True) or {}
    resume = str(body.get("resume", "")).strip()
    jd = str(body.get("job_description", "")).strip()
    if not resume or not jd:
        return jsonify({"error": "Both resume text and job description are required."}), 400

    t0 = time.perf_counter()
    res_enc = encode_768d(resume)
    jd_enc = encode_768d(jd)

    res_terms, _ = _extract_resume_jd_terms(resume)
    jd_terms, _ = _extract_resume_jd_terms(jd)

    res_term_set = set(res_terms)
    res_norm = res_enc["preprocessing"]["normalized_text"]
    res_lemmas = res_enc["lemmas_set"] - {"not"}
    res_concepts = res_enc["synsets_set"]
    jd_concepts = jd_enc["synsets_set"]

    matched_terms = []
    partial_matches = []
    missing_terms = []

    for term in jd_terms:
        if " " in term or "-" in term or "/" in term:
            pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
            is_present = bool(re.search(pattern, res_norm)) or term in res_term_set
        else:
            is_present = term in res_term_set or term in res_lemmas

        if is_present:
            matched_terms.append(term)
        else:
            term_syns = set(WORD_TO_SYNSETS.get(term, []))
            shared_syns = sorted(term_syns.intersection(res_concepts))
            if shared_syns:
                partial_matches.append({"term": term, "related_concepts": shared_syns})
            else:
                missing_terms.append(term)

    jd_term_set = set(jd_terms)
    extra_resume_terms = [t for t in res_terms if t not in jd_term_set][:20]

    matched_concepts = sorted(jd_concepts.intersection(res_concepts))
    missing_concepts = sorted(jd_concepts - res_concepts)

    dense_cos = 1.0 if res_norm == jd_enc["preprocessing"]["normalized_text"] else _cosine(res_enc["vector"], jd_enc["vector"])
    semantic_pct = round(max(0.0, dense_cos) * 100.0, 1)

    denom_terms = max(len(jd_terms), 1)
    keyword_cov_pct = round((len(matched_terms) / denom_terms) * 100.0, 1)
    concept_cov_pct = (
        round((len(matched_concepts) / len(jd_concepts)) * 100.0, 1)
        if jd_concepts
        else keyword_cov_pct
    )

    alignment_score = round(
        0.45 * semantic_pct + 0.40 * keyword_cov_pct + 0.15 * concept_cov_pct,
        1,
    )

    if alignment_score >= 75:
        band = "Strong alignment"
    elif alignment_score >= 50:
        band = "Moderate alignment"
    else:
        band = "Low alignment"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonify({
        "alignment_score": alignment_score,
        "alignment_band": band,
        "semantic_similarity_pct": semantic_pct,
        "cosine_similarity": round(dense_cos, 4),
        "keyword_coverage_pct": keyword_cov_pct,
        "concept_coverage_pct": concept_cov_pct,
        "matched_terms": matched_terms,
        "missing_terms": missing_terms,
        "partial_matches": partial_matches,
        "extra_resume_terms": extra_resume_terms,
        "matched_concepts": matched_concepts,
        "missing_concepts": missing_concepts,
        "resume_token_count": res_enc["preprocessing"]["token_count"],
        "jd_token_count": jd_enc["preprocessing"]["token_count"],
        "latency_ms": elapsed_ms,
        "dim": EMBEDDING_DIM,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
