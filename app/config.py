import hashlib
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(name=None):
    name = name or os.environ.get("AGENT_CONFIG", "baseline")
    path = os.path.join(ROOT, "configs", f"{name}.yaml")
    raw = open(path, encoding="utf-8").read()
    cfg = yaml.safe_load(raw)
    prompt_path = os.path.join(ROOT, cfg["prompt"]["system_file"])
    prompt_text = open(prompt_path, encoding="utf-8").read()
    cfg["prompt"]["text"] = prompt_text

    digest = hashlib.sha256((raw + prompt_text).encode()).hexdigest()[:12]
    cfg["config_hash"] = digest
    cfg["full_version"] = f"{cfg['name']}@{cfg['version']}+{digest}"

    if os.environ.get("LLM_PROVIDER"):
        cfg["llm"]["provider"] = os.environ["LLM_PROVIDER"]
    if os.environ.get("LLM_BASE_URL"):
        cfg["llm"]["base_url"] = os.environ["LLM_BASE_URL"]
    if os.environ.get("EMBEDDINGS_PROVIDER"):
        cfg["embeddings"]["provider"] = os.environ["EMBEDDINGS_PROVIDER"]
    return cfg
