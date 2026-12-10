# Day 19: embeddings: each character becomes a learned vector, then a layer turns it into scores.
# Run from the project root:  venv_gpt/bin/python src/embeddings.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from batches import get_batch, itos, stoi  # our own file from the same folder

torch.manual_seed(1)
V = len(stoi)  # vocabulary size, 65
C = 16  # embedding size: numbers per character


# A model is a class that inherits from nn.Module.
# __init__ creates the pieces (their numbers become trainable parameters); forward says how data flows.
class TinyLM(nn.Module):
    def __init__(self, V, C):
        super().__init__()  # sets up the nn.Module machinery (tracking parameters, etc.)
        self.emb = nn.Embedding(V, C)  # id -> vector of C numbers
        self.head = nn.Linear(C, V)  # vector of C numbers -> V scores (a matrix multiply plus a bias)

    def forward(self, x):
        return self.head(self.emb(x))  # (B, T) -> (B, T, C) -> (B, T, V)


model = TinyLM(V, C)
print("parameters:", sum(p.numel() for p in model.parameters()), "(a plain 65x65 table has", V * V, ")")  # numel: how many numbers

x, y = get_batch("train", batch_size=4, block_size=8)
vectors = model.emb(x)
logits = model(x)
print("ids", tuple(x.shape), "-> vectors", tuple(vectors.shape), "-> logits", tuple(logits.shape))
assert vectors.shape == (4, 8, C) and logits.shape == (4, 8, V)

# cross_entropy wants a list of examples: (examples, V) scores and (examples,) targets.
# view() reshapes without changing the numbers: merge the batch and time directions.
B, T = x.shape
loss = F.cross_entropy(logits.view(B * T, V), y.view(B * T))
print(f"loss before training: {loss.item():.4f}")


# Average loss over a few random batches. no_grad(): we only measure, so no graph is kept.
def eval_loss(split):
    total = 0.0
    with torch.no_grad():
        for _ in range(30):
            xb, yb = get_batch(split, 256, 8)
            total += F.cross_entropy(model(xb).view(-1, V), yb.view(-1)).item()  # -1 in view means "work it out"
    return total / 30


opt = torch.optim.SGD(model.parameters(), lr=10.0)
for step in range(1, 3001):
    xb, yb = get_batch("train", batch_size=256, block_size=8)
    logits = model(xb)
    loss = F.cross_entropy(logits.view(-1, V), yb.view(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(f"step {step:4}  train loss {eval_loss('train'):.4f}  validation loss {eval_loss('val'):.4f}")
assert eval_loss("train") < 2.7  # not far above the plain bigram's 2.46


# Cosine similarity: dot product divided by both lengths. 1 = same direction, 0 = unrelated, -1 = opposite.
def cosine(a, b):
    ea, eb = model.emb.weight[stoi[a]], model.emb.weight[stoi[b]]
    return (ea @ eb / (ea.norm() * eb.norm())).item()


print("\ncosine similarity of learned character vectors:")
for a, b in [("a", "e"), ("e", "o"), ("a", "z"), ("t", "h"), ("b", "p")]:
    print(f"  {a!r} vs {b!r}: {cosine(a, b):+.2f}")
