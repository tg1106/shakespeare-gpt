# shakespeare-gpt

A small character-level GPT, built from scratch and trained on Shakespeare, to learn how a GPT works. Part of a public build-in-progress series.

**Status: in progress.** I add one small script a day. Right now the repo has the math, a hand-written autograd engine, and a bigram model in PyTorch. Attention and the transformer come next.

## The goal

A tiny GPT that runs on a laptop and covers the full path:

1. Tokenization (characters)
2. Next-character prediction
3. Self-attention, `softmax(QK^T / sqrt(d_k)) V`, with a causal mask
4. Positional encoding
5. Loss and perplexity
6. Temperature sampling

The math and the reasoning matter more than speed, so every script starts from a small worked idea before the code.

## Progress

| Phase | Topic | State |
|---|---|---|
| 1 | Python, NumPy and the math: tokenizer, bigram counts, vectors, matrices, derivatives, chain rule, softmax and cross-entropy | done |
| 2 | Learning by hand: `Value` autograd engine, neuron, layer, MLP, bigram model from counts and as a trained network, loss and perplexity | done |
| 3 | PyTorch and the GPT: tensors, autograd, bigram model, train/val split, batches, embeddings | in progress |
| 3 | Attention, multi-head, transformer block, full GPT, training, sampling, attention heatmap | next |

## Layout

```
data/input.txt     tiny Shakespeare (about 1.1M characters)
src/               one script per topic
  tokenizer.py       character-level encode/decode
  bigrams.py         bigram counts and probabilities
  vectors.py         vectors, dot product
  matrices.py        matrix multiply and shapes
  derivatives.py     numerical derivative
  chain_rule.py      partial derivatives and the chain rule
  softmax.py         exp, log, softmax, cross-entropy, perplexity
  value.py           Value: numbers that remember how they were made, with backward()
  mlp.py             neuron, layer, MLP built from Value
  bigram_model.py    bigram model from counts: NLL and sampling
  bigram_trained.py  the same model trained by gradient descent (NumPy)
  loss_checkpoint.py loss and perplexity checkpoint
  tensors.py         tensors and matmul in PyTorch
  autograd.py        PyTorch autograd checked against Value
  bigram_torch.py    bigram model in PyTorch with a training loop
  batches.py         train/val split and get_batch
  embeddings.py      learned character vectors
```

## Run it

Needs Python 3 and, for the later scripts, NumPy and PyTorch.

```bash
python3 -m venv venv_gpt
venv_gpt/bin/pip install numpy torch
```

Run every script from the project root:

```bash
python3 src/tokenizer.py              # early scripts use only the standard library
venv_gpt/bin/python src/embeddings.py # scripts that use NumPy or PyTorch
```

Each script's first lines say which one to use.

## Reference

The structure follows Sebastian Raschka's *Build a Large Language Model (From Scratch)*, with characters instead of sub-word tokens and a much smaller model. The math follows *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong). The code is written for this project, not copied from either book.

## Follow along

I post each step on LinkedIn: https://www.linkedin.com/in/tharun-gopinath
