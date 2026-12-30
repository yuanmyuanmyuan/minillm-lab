from __future__ import annotations

import unittest

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed yet; run setup_env.ps1 to enable torch tests.")
class TestTorchModules(unittest.TestCase):
    def test_rope_relative_position_invariance(self) -> None:
        from minillm.model.layers import apply_rope, precompute_rope_cache

        torch.manual_seed(0)
        head_dim = 32
        cos, sin = precompute_rope_cache(head_dim, max_seq_len=64)
        q = torch.randn(1, 1, 1, head_dim)
        k = torch.randn(1, 1, 1, head_dim)

        # Dot product between pos 5 & pos 12 must equal dot product between pos 20 & pos 27 (delta = 7)
        q5 = apply_rope(q, cos[5:6], sin[5:6])
        k12 = apply_rope(k, cos[12:13], sin[12:13])
        q20 = apply_rope(q, cos[20:21], sin[20:21])
        k27 = apply_rope(k, cos[27:28], sin[27:28])

        dot1 = (q5 * k12).sum()
        dot2 = (q20 * k27).sum()
        self.assertTrue(torch.allclose(dot1, dot2, atol=1e-5))

    def test_kv_cache_numerical_equivalence(self) -> None:
        from minillm.config import ModelConfig
        from minillm.model.attention import KVCache
        from minillm.model.transformer import MiniLLM

        torch.manual_seed(42)
        cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
        model = MiniLLM(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, 12))

        with torch.no_grad():
            full_logits, _ = model(ids)

            cache = KVCache(cfg.n_layers)
            # Prefill first 8 tokens, then decode 4 tokens one by one
            p_logits, _ = model(ids[:, :8], kv_cache=cache, start_pos=0)
            step_logits = [p_logits]
            for pos in range(8, 12):
                l_step, _ = model(ids[:, pos : pos + 1], kv_cache=cache, start_pos=pos)
                step_logits.append(l_step)
            cached_logits = torch.cat(step_logits, dim=1)

        self.assertTrue(torch.allclose(full_logits, cached_logits, atol=1e-4))

    def test_lora_zero_init_and_merge_equivalence(self) -> None:
        from minillm.config import LoRAConfig, ModelConfig
        from minillm.model.transformer import MiniLLM
        from minillm.peft.lora import inject_lora, merge_lora

        torch.manual_seed(7)
        cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
        model = MiniLLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 10))

        with torch.no_grad():
            base_logits, _ = model(x)

        stats = inject_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))
        self.assertGreater(stats["replaced_layers"], 0)
        self.assertLess(stats["trainable_pct"], 25.0)

        with torch.no_grad():
            init_logits, _ = model(x)
        self.assertTrue(torch.allclose(base_logits, init_logits, atol=1e-5))

        # Mutate lora_B so delta_W != 0, then verify merge_lora preserves output identically
        for name, p in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.05)

        with torch.no_grad():
            lora_logits, _ = model(x)
        merge_lora(model)
        with torch.no_grad():
            merged_logits, _ = model(x)
        self.assertTrue(torch.allclose(lora_logits, merged_logits, atol=1e-5))

    def test_int8_quantization_fidelity(self) -> None:
        from minillm.config import ModelConfig
        from minillm.model.transformer import MiniLLM
        from minillm.quant.int8_linear import quantization_report, quantize_model_int8

        torch.manual_seed(11)
        cfg = ModelConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
        model = MiniLLM(cfg).eval()
        q_model = quantize_model_int8(model)
        x = torch.randint(0, cfg.vocab_size, (2, 12))
        rep = quantization_report(model, q_model, x)
        self.assertGreater(rep["compression_ratio"], 2.0)
        self.assertGreater(rep["cosine_similarity"], 0.995)

    def test_sft_prompt_masking_and_mini_training_convergence(self) -> None:
        from minillm.config import ModelConfig, TrainConfig
        from minillm.data.dataset import SFTDataset, default_sft_samples
        from minillm.engine.trainer import Trainer
        from minillm.model.transformer import MiniLLM
        from minillm.tokenizer import ByteTokenizer

        torch.manual_seed(123)
        tok = ByteTokenizer()
        ds = SFTDataset(default_sft_samples()[:4], tok, max_seq_len=96)
        x0, y0 = ds[0]
        self.assertEqual(int(y0[0].item()), -100)
        self.assertTrue(bool((y0 != -100).any()))

        cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=96)
        model = MiniLLM(cfg)
        tcfg = TrainConfig(batch_size=4, max_steps=15, lr=5e-3, warmup_steps=2, log_interval=15, dtype="float32")
        res = Trainer(model, tcfg, device=torch.device("cpu")).train(ds, save_checkpoint=False)
        self.assertLess(res["final_loss"], res["initial_loss"])


if __name__ == "__main__":
    unittest.main()
