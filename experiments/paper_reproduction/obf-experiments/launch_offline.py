"""Offline workaround for Transformers 4.57.3 Qwen tokenizer metadata lookup.

Its mistral regex detector unconditionally calls model_info even offline.
Qwen3-4B is not a Mistral-derived tokenizer; skip that metadata query only.
All tensor/inference code is the official repository, with no operator change.
"""
import runpy
import sys
from types import SimpleNamespace
import huggingface_hub

original = huggingface_hub.model_info

def model_info(repo_id, *args, **kwargs):
    if repo_id == "Qwen/Qwen3-4B":
        return SimpleNamespace(tags=[])
    return original(repo_id, *args, **kwargs)

huggingface_hub.model_info = model_info
sys.argv[0] = "/home/hoangu/paper-reproduction/obf/run.py"
sys.path.insert(0, "/home/hoangu/paper-reproduction/obf")
runpy.run_path(sys.argv[0], run_name="__main__")
