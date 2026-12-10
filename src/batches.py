# Day 18: train/validation split, and get_batch: random context windows of characters.
# Run from the project root:  venv_gpt/bin/python src/batches.py

import torch

torch.manual_seed(1)  # fixed seed: the same random windows every run

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def decode(ids):
    return "".join(itos[int(i)] for i in ids)  # int(i) turns a one-number tensor into a plain int


data = torch.tensor([stoi[ch] for ch in text])

# Split by position: the first 90% trains, the last 10% is held out for validation.
# shortcut: one cut at 90% means the validation part is one contiguous stretch of the book; fine here.
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
assert len(train_data) + len(val_data) == len(data)

block_size = 8  # context window: how many characters the model reads at once
batch_size = 4  # how many windows per batch


def get_batch(split, batch_size=batch_size, block_size=block_size):  # defaults are the values above
    d = train_data if split == "train" else val_data
    # random start positions; the - block_size keeps every window (and its +1 shift) inside the data
    starts = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in starts])  # stack joins rows into one (batch, block) tensor
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in starts])  # the same window shifted one to the right
    return x, y


# The demo below runs only when this file is run directly, not when another file imports from it.
if __name__ == "__main__":
    print(f"train: {len(train_data)} chars | validation: {len(val_data)} chars")
    x, y = get_batch("train")
    print("\nx shape:", tuple(x.shape), "| y shape:", tuple(y.shape))
    print("x:\n", x)
    print("y:\n", y)
    assert x.shape == (batch_size, block_size) and y.shape == (batch_size, block_size)
    assert (y[:, :-1] == x[:, 1:]).all()  # y is x moved one place: y[t] is the character after x[t]

    # One window holds block_size lessons: each prefix of x predicts the next character in y.
    print(f"\nwindow 0 is {decode(x[0])!r}; its {block_size} lessons:")  # !r shows quotes and \n
    for t in range(block_size):
        print(f"  context {decode(x[0, : t + 1])!r:12} -> target {decode(y[0, t : t + 1])!r}")

    # The validation batch comes from the held-out part only.
    xv, yv = get_batch("val")
    print("\na validation window:", repr(decode(xv[0])))
