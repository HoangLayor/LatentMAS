"""GPU codec sanity check on synthetic data; no model, small memory footprint."""
import json
import torch
from transformers.cache_utils import DynamicCache
from codec import compress_handoff

assert torch.cuda.is_available(), 'CUDA GPU required'
torch.manual_seed(42)
pairs = tuple((torch.randn(1, 4, 96, 128, device='cuda', dtype=torch.bfloat16),
               torch.randn(1, 4, 96, 128, device='cuda', dtype=torch.bfloat16)) for _ in range(2))
latent = list(range(48, 64))
result = {'device': torch.cuda.get_device_name(), 'modes': {}}
for mode in ('int8', 'int4', 'latent_int4'):
    cache = DynamicCache.from_legacy_cache(pairs)
    decoded, metrics = compress_handoff(cache, mode, latent, profile=True)
    assert decoded.get_seq_length() == 96
    assert metrics['wire_bytes'] < metrics['original_kv_bytes']
    assert metrics['wire_bytes'] == metrics['packed_tensor_bytes']+metrics['header_bytes']+metrics['index_bytes']
    err = (decoded[0][0].float()-pairs[0][0].float()).norm()/pairs[0][0].float().norm()
    if mode == 'latent_int4':
        assert torch.equal(decoded[0][0][:, :, latent], pairs[0][0][:, :, latent])
    metrics['profile'] = metrics['profile'][:2]
    metrics['relative_error_layer0_key'] = float(err)
    result['modes'][mode] = metrics
print(json.dumps(result, indent=2))
