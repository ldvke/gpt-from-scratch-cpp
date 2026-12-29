# gpt-from-scratch-cpp

A small character-level GPT in C++20, including the tensors, automatic gradients, training and text generation. No ML libraries.

## Architecture

- **Autograd:** each `Tensor` stores its inputs and the operation that made it. `backward` walks that graph in reverse.
- **Embeddings:** letter + position, 55 letters, 256-letter context, size 128
- **4 transformer blocks:** single-head causal self-attention and a ReLU MLP (128 → 512 → 128), each with pre-layer norm and a residual connection
- **Output:** layer norm, then a linear layer to one score per letter
- **Training:** cross-entropy loss, Adam at 0.001, random 256-letter windows, last 10% of the text held out

767,744 weights in total. No biases, and layer norm has no learned gain or bias.

After 30,000 turns on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) validation set, the held-out loss is 1.20. Gradients match PyTorch to within 2.7e-14.

## Files

| File | Contents |
|---|---|
| `tensor.cpp` | The engine, model, training and chat mode |
| `main.cpp` | Earlier scalar version of the autograd engine |
| `get_stories.py` | Downloads and cleans the training text |
| `check_pytorch.py` | PyTorch version of the forward and backward pass, for comparison |

## Build and run

Needs g++ with C++20 and Python 3. On x86, use `-march=native` instead of `-mcpu=native`.

Train (saves `weights.bin` every 1,000 turns):

```bash
python3 get_stories.py
g++ -std=c++20 -O3 -mcpu=native tensor.cpp -o tensor
./tensor
```

Generate text from a prompt:

```bash
cp weights.bin weights_stories.bin
g++ -std=c++20 -O3 -mcpu=native -DCHAT tensor.cpp -o chat
echo "once upon a time" | ./chat
```
