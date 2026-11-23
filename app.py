import os
import sys
from flask import Flask, send_from_directory, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)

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
        "embedding_dimension": 768,
        "tokenizer": "WordPiece"
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
