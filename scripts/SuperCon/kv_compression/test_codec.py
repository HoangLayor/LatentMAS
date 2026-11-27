import unittest
import torch
from transformers.cache_utils import DynamicCache
from codec import pack, unpack, compress_handoff

class CodecTest(unittest.TestCase):
    def test_invalid_bits_rejected(self):
        with self.assertRaises(ValueError): pack(torch.zeros(32), 3)
    def test_4bit_packing_and_zero(self):
        x = torch.tensor([0., 1., -1., 0.5]*8, dtype=torch.bfloat16).reshape(1,1,1,32)
        encoded = pack(x, 4)
        self.assertEqual(encoded['data'].numel(), 16)
        self.assertEqual(encoded['data'].element_size(), 1)
        self.assertLess(float((unpack(encoded, x.dtype)-x).abs().max()), 0.1)
        self.assertTrue(torch.isfinite(unpack(pack(torch.zeros_like(x), 4), x.dtype)).all())
    def test_mixed_preserves_latent_and_bytes_include_indices(self):
        torch.manual_seed(7)
        k = torch.randn(1, 2, 10, 32, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cache = DynamicCache.from_legacy_cache(((k, v),))
        out, metrics = compress_handoff(cache, 'latent_int4', [1,5], profile=True)
        self.assertTrue(torch.equal(out[0][0][:,:, [1,5],:], k[:,:, [1,5],:]))
        self.assertEqual(metrics['index_bytes'], 8)
        self.assertEqual(metrics['original_kv_bytes'], 2560)
        self.assertEqual(metrics['wire_bytes'], metrics['packed_tensor_bytes'] + metrics['index_bytes'] + metrics['header_bytes'])
        self.assertEqual(len(metrics['profile']), 4)
        self.assertLess(metrics['wire_bytes'], metrics['original_kv_bytes'])
    def test_int8_more_accurate_than_int4(self):
        torch.manual_seed(3)
        x = torch.randn(1,2,10,128,dtype=torch.bfloat16)
        a = unpack(pack(x, 8), x.dtype)
        b = unpack(pack(x, 4), x.dtype)
        self.assertLess((a.float()-x).norm(), (b.float()-x).norm())

if __name__ == '__main__': unittest.main()
