import torch

import comfy.ldm.minimax.model as minimax_model
import comfy.ops


def test_h3_attention_makes_qkv_contiguous_only_on_amd(monkeypatch):
    attention = minimax_model.Attention(
        hidden=8,
        heads=2,
        head_dim=4,
        eps=1e-5,
        dtype=torch.float32,
        device="cpu",
        operations=comfy.ops.disable_weight_init,
    )
    x = torch.randn(5, 8)
    layouts = []

    def capture_attention(q, k, v, heads, **kwargs):
        layouts.append(tuple(t.is_contiguous() for t in (q, k, v)))
        return q.transpose(1, 2).reshape(1, q.shape[2], heads * q.shape[3])

    monkeypatch.setattr(minimax_model, "optimized_attention", capture_attention)

    monkeypatch.setattr(minimax_model.comfy.model_management, "is_amd", lambda: False)
    non_amd_output = attention(x)

    monkeypatch.setattr(minimax_model.comfy.model_management, "is_amd", lambda: True)
    amd_output = attention(x)

    assert layouts == [(False, False, False), (True, True, True)]
    torch.testing.assert_close(amd_output, non_amd_output)
