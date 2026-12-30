from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from minillm.config import load_lab_config
from minillm.tokenizer import ByteTokenizer


class TestCoreWithoutTorch(unittest.TestCase):
    def test_load_configs(self) -> None:
        root = Path(__file__).resolve().parent.parent
        tiny = load_lab_config(root / "configs" / "tiny_debug.yaml")
        self.assertEqual(tiny.model.dim, 128)
        self.assertEqual(tiny.model.head_dim, 32)
        self.assertEqual(tiny.model.resolved_hidden_dim % 64, 0)

        big = load_lab_config(root / "configs" / "rtx5070ti_small.yaml")
        self.assertEqual(big.model.dim, 512)
        self.assertEqual(big.model.n_layers, 12)
        self.assertEqual(big.model.n_kv_heads, 2)

    def test_byte_tokenizer_roundtrip_and_persistence(self) -> None:
        tok = ByteTokenizer()
        self.assertEqual(tok.vocab_size, 261)
        sample = "南京大学数学硕士 · RoPE + GQA + LoRA 测试 123!"
        ids = tok.encode(sample, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.BOS_ID)
        self.assertEqual(ids[-1], tok.EOS_ID)
        self.assertEqual(tok.decode(ids, skip_special=True), sample)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tok.json"
            tok.save(p)
            loaded = ByteTokenizer.load(p)
            self.assertEqual(loaded.decode(ids, skip_special=True), sample)


if __name__ == "__main__":
    unittest.main()
