import torch
import torch.nn.functional as F

VOCAB, LENGTH, SIZE, BLOCKS = 36, 64, 32, 2


def grid(p, rows, cols):
    values = [((i * i + p) * 7 % 11 - 5.0) * 0.1 for i in range(rows * cols)]
    return torch.tensor(values, dtype=torch.float64).reshape(rows, cols).requires_grad_()


shapes = [("letters", VOCAB, SIZE), ("positions", LENGTH, SIZE)]
for b in range(BLOCKS):
    shapes += [(f"block {b} Wk", SIZE, SIZE), (f"block {b} Wq", SIZE, SIZE), (f"block {b} Wv", SIZE, SIZE),
               (f"block {b} W1", SIZE, 4 * SIZE), (f"block {b} W2", 4 * SIZE, SIZE)]
shapes.append(("W", SIZE, VOCAB))
params = [grid(p, rows, cols) for p, (_, rows, cols) in enumerate(shapes)]

ids = torch.tensor([(i * i + 3) % VOCAB for i in range(LENGTH)])
targets = torch.tensor([(i * 5 + 1) % VOCAB for i in range(LENGTH)])

x = F.embedding(ids, params[0]) + params[1]
for b in range(BLOCKS):
    Wk, Wq, Wv, W1, W2 = params[2 + 5 * b: 7 + 5 * b]
    n = F.layer_norm(x, (SIZE,))
    x = x + F.scaled_dot_product_attention(n @ Wq, n @ Wk, n @ Wv, is_causal=True)
    x = x + F.relu(F.layer_norm(x, (SIZE,)) @ W1) @ W2
scores = F.layer_norm(x, (SIZE,)) @ params[-1]
loss = F.cross_entropy(scores, targets)
loss.backward()

with open("cpp_results.txt") as file:
    cpp = torch.tensor([float(line) for line in file], dtype=torch.float64)

checks = [("loss", loss.detach().reshape(1)), ("scores", scores.detach())]
checks += [(name + " grads", param.grad) for (name, _, _), param in zip(shapes, params)]
expected = sum(values.numel() for _, values in checks)
assert len(cpp) == expected, f"C++ wrote {len(cpp)} numbers, expected {expected}"

start = 0
all_match = True
for name, values in checks:
    mine = cpp[start: start + values.numel()]
    start += values.numel()
    difference = (mine - values.flatten()).abs().max().item()
    match = difference < 1e-9
    all_match = all_match and match
    print(f"{name:20} largest value {values.abs().max().item():9.2e}   worst difference {difference:.1e}   {'ok' if match else 'MISMATCH'}")
print("EVERYTHING MATCHES" if all_match else "SOMETHING DIFFERS")