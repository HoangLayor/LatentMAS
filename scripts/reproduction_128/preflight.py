"""Small random CPU model: dependency/cache API check, not benchmark evaluation."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'upstream'))
from models import ModelWrapper,_past_length
from methods.latent_mas import LatentMASMethod
from transformers import Qwen3Config,Qwen3ForCausalLM

torch.set_num_threads(1)
torch.manual_seed(42)
w=ModelWrapper.__new__(ModelWrapper)
w.device=torch.device('cpu')
w.args=SimpleNamespace(latent_space_realign=True)
w._latent_realign_matrices={}
w.model=Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,use_sliding_window=False)).eval()
w.tokenizer=SimpleNamespace(pad_token_id=0,decode=lambda ids,**kw:str(ids.tolist()))
x=torch.tensor([[1,2,3]])
cache=None
for i in range(3):
    cache=w.generate_latent_batch(x,latent_steps=2,past_key_values=cache)
    assert _past_length(cache)==(i+1)*5
out,_=w.generate_text_batch(x,max_new_tokens=2,past_key_values=cache)
assert len(out)==1
print('PASS: upstream imports, realignment, three latent agents/cache transfers, final decode; tiny random CPU model only.')
