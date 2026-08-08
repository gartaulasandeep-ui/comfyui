import torch

import comfy.ldm.minimax.model as minimax_model
import comfy.ops


def test_h3_attention_makes_qkv_contiguous_only_on_gfx1151(monkeypatch):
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

    monkeypatch.setattr(minimax_model.comfy.model_management, "is_amd", lambda: True)
    properties = type("Props", (), {"gcnArchName": "gfx1100"})()
    monkeypatch.setattr(minimax_model.torch.cuda, "get_device_properties", lambda device: properties)
    gfx1100_output = attention(x)

    properties.gcnArchName = "gfx1151"
    gfx1151_output = attention(x)

    assert layouts == [(False, False, False), (True, True, True)]
    torch.testing.assert_close(gfx1151_output, gfx1100_output)
