from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'pilot.py').read_text()
source = source.replace('OUT = ROOT / "results"', 'OUT = ROOT / "results_chat"')
source = source.replace('tok("\\nQuestion: " + question + "\\nAnswer:", return_tensors="pt", add_special_tokens=False)', 'tok("\\nQuestion: " + question + "<|im_end|>\\n<|im_start|>assistant\\n", return_tensors="pt", add_special_tokens=False)')
source = source.replace("cache_for('Context: '+row['context'])", "cache_for('<|im_start|>system\\nAnswer the question using the context. Respond only with the short answer.\\n<|im_end|>\\n<|im_start|>user\\nContext: '+row['context'])")
source = source.replace("'decoding':'greedy; max 32 tokens'", "'decoding':'greedy; max 32 tokens; chat markers with system instruction to answer briefly'")
assert source.count('Respond only with the short answer') == 2
assert 'results_chat' in source
(root / 'pilot_chat.py').write_text(source)
