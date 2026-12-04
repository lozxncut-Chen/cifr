import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

def read(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"No examples in {path}")
    for row in rows:
        if not isinstance(row.get("sentence1"), str) or not isinstance(row.get("sentence2", ""), str):
            raise ValueError(f"Expected sentence1 and optional sentence2 text fields in {path}")
    pair = "sentence2" in rows[0]
    if any(("sentence2" in row) != pair for row in rows):
        raise ValueError(f"Use either paired or single sentences consistently in {path}")
    return rows


def digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path):
    if not path.is_dir():
        raise ValueError("Provide a local Hugging Face checkpoint directory")
    weights = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError(f"No model weights in {path}")
    config_names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
    files = [path / name for name in config_names if (path / name).is_file()] + weights
    hashed = hashlib.sha256()
    for file in files:
        hashed.update(f"{file.name}:{digest(file)}\n".encode())
    return hashed.hexdigest()


def write(path, content):
    serialized = json.dumps(content, indent=2, allow_nan=False) + "\n"
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(serialized)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
