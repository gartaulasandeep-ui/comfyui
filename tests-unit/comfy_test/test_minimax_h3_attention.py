import torch

import comfy.ldm.minimax.model as minimax_model
import comfy.ops


def test_h3_attention_makes_large_qkv_contiguous_only_on_gfx1151(monkeypatch):
    attention = minimax_model.Attention(
        hidden=8,
        heads=2,
        head_dim=128,
        eps=1e-5,
        dtype=torch.float32,
        device="cpu",
        operations=comfy.ops.disable_weight_init,
    )
    x = torch.randn(5000, 8)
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


def make_qkv(seq=5000, dim=128, contiguous=False):
    if contiguous:
        return tuple(torch.randn(1, 2, seq, dim) for _ in range(3))
    fused = torch.randn(seq, 6 * dim)
    return tuple(x.view(seq, 2, dim).transpose(0, 1).unsqueeze(0) for x in fused.split(2 * dim, dim=-1))


def test_h3_qkv_contiguous_gate_rejects_unvalidated_inputs(monkeypatch):
    cases = [
        (False, make_qkv()),
        (True, make_qkv(seq=4096)),
        (True, make_qkv(dim=64)),
        (True, make_qkv(contiguous=True)),
    ]

    for is_amd, inputs in cases:
        probe_calls = []
        monkeypatch.setattr(minimax_model.comfy.model_management, "is_amd", lambda: is_amd)
        monkeypatch.setattr(minimax_model.torch.cuda, "get_device_properties", lambda device: probe_calls.append(device))
        outputs = minimax_model._contiguous_qkv_for_gfx1151(*inputs)
        assert probe_calls == []
        assert all(output is original for output, original in zip(outputs, inputs))


def test_h3_qkv_contiguous_gate_fails_closed_on_arch_probe_error(monkeypatch):
    monkeypatch.setattr(minimax_model.comfy.model_management, "is_amd", lambda: True)
    monkeypatch.setattr(minimax_model.torch.cuda, "get_device_properties", lambda device: (_ for _ in ()).throw(RuntimeError("probe failed")))
    inputs = make_qkv()

    outputs = minimax_model._contiguous_qkv_for_gfx1151(*inputs)

    assert all(output is original for output, original in zip(outputs, inputs))
