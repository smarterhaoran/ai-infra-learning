"""CPU PyTorch exercises for understanding the Transformer forward path."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from torch import nn


def layout():
    original = torch.arange(24).reshape(2, 3, 4)
    transposed = original.transpose(1, 2)
    contiguous = transposed.contiguous()
    print("strides:", original.stride(), transposed.stride(), contiguous.stride())
    assert transposed.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
    assert contiguous.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
    assert not transposed.is_contiguous()


def inference():
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(1.0))
    sample = torch.ones(1, 4)
    with torch.inference_mode():
        training = model(sample)
    model.eval()
    evaluation = model(sample)
    with torch.inference_mode():
        served = model(sample)
    assert training.count_nonzero() == 0
    assert evaluation.requires_grad and not served.requires_grad
    torch.testing.assert_close(evaluation, served)
    print("training dropout zeros output; eval preserves autograd; inference_mode disables it")


def grouped_attention():
    queries = torch.randn(1, 4, 3, 2)
    keys, values = (torch.randn(1, 2, 3, 2) for _ in range(2))
    repeated_k, repeated_v = (tensor.repeat_interleave(2, dim=1) for tensor in (keys, values))
    output = F.scaled_dot_product_attention(queries, repeated_k, repeated_v, is_causal=True)
    grouped = []
    for i in range(keys.size(1)):
        grouped.append(F.scaled_dot_product_attention(
            queries[:, 2 * i : 2 * i + 2], keys[:, i : i + 1], values[:, i : i + 1],
            is_causal=True,
        ))
    torch.testing.assert_close(torch.cat(grouped, dim=1), output)
    print(f"output={tuple(output.shape)} compact K elements={keys.numel()} repeated={repeated_k.numel()}")


def norms():
    x = torch.tensor([[1.0, 2.0, 4.0]])
    layer_norm = torch.nn.LayerNorm(3, eps=0)
    rms_norm = torch.nn.RMSNorm(3, eps=0)
    centered = layer_norm(x)
    uncentered = rms_norm(x)
    torch.testing.assert_close(centered, layer_norm(x + 10))
    assert not torch.allclose(uncentered, rms_norm(x + 10))
    torch.testing.assert_close(uncentered.square().mean(), torch.ones(()))
    print(f"layer mean={centered.mean():.5f}; rms_norm mean={uncentered.mean():.5f}")


def swiglu():
    value = torch.tensor([-2.0, 1.0, 3.0])
    gate = torch.tensor([0.0, 1.0, -1.0])
    activated = F.silu(gate) * value
    torch.testing.assert_close(activated, gate * torch.sigmoid(gate) * value)
    print([round(float(item), 4) for item in activated])


class Decoder(nn.Module):
    """Single toy decoder block with tied input and output weights."""

    def __init__(self, vocabulary=11, width=8):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width)
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, 2 * width, bias=False)
        self.up = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(2 * width, width, bias=False)
        self.output = nn.Linear(width, vocabulary, bias=False)
        self.output.weight = self.embedding.weight

    def forward(self, ids):
        x = self.embedding(ids)
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
        ).squeeze(1)
        x = x + self.project(attended)
        normalized = self.norm(x)
        x = x + self.down(F.silu(self.gate(normalized)) * self.up(normalized))
        return self.output(x)


def checkpoint():
    model = Decoder().eval()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "weights.pt"
        torch.save(model.state_dict(), path)
        restored = Decoder().eval()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        ids = torch.tensor([[1, 5, 9]])
        torch.testing.assert_close(model(ids), restored(ids))
    assert model.embedding.weight is model.output.weight
    print("checkpoint restored; embedding and lm_head share a Parameter")


def review():
    model = Decoder().eval()
    prefix = torch.tensor([[1, 5, 9]])
    extended = torch.tensor([[1, 5, 9, 7]])
    with torch.inference_mode():
        logits = model(prefix)
        torch.testing.assert_close(logits, model(extended)[:, : prefix.size(1)])
        next_id = logits[:, -1].argmax(dim=-1)
    assert logits.shape == (1, 3, 11)
    print(f"logits={tuple(logits.shape)} next token shape={tuple(next_id.shape)}")
    checkpoint()


if __name__ == "__main__":
    tasks = {8: layout, 9: inference, 10: grouped_attention, 11: norms,
             12: swiglu, 13: checkpoint, 14: review}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int, choices=tasks)
    torch.manual_seed(0)
    tasks[parser.parse_args().day]()
