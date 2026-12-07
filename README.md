# Neural Networks from Scratch: MNIST Classifier

A compilation of neural network implementations for an MNIST digit classifier, progressively descending one abstraction layer at a time:

1. **PyTorch** (`nn_pytorch.py`) — High-level autograd & GPU-accelerated tensor operations
2. **NumPy** (`nn_numpy.py`) — Manual forward/backward passes with vectorized CPU array operations
3. **C** (`nn_c.c`) — Raw CPU implementation with manual memory management and explicit loops
4. **CUDA** (`nn_cuda.cu`) — Custom GPU kernels for parallelized matrix operations

---

## Benchmarks (10 Epochs)

### Summary Comparison

| Implementation | Total Time | Final Loss | Run Command |
| :--- | :---: | :---: | :--- |
| **PyTorch** | **1.41s** (`1.4080s`) | `0.0550` | `python nn_pytorch.py` |
| **NumPy** | **63.7s** | `0.0125` | `python nn_numpy.py` |
| **C (CPU)** | **163.0s** | `0.0285` | `gcc -Wall nn_c.c -o nn_c -lm && ./nn_c` |
| **CUDA** | **2.6s** | `0.9327` | `nvcc nn_cuda.cu -o nn_cuda && ./nn_cuda` |

### Detailed Timing Breakdown

| Phase | PyTorch | NumPy | C (CPU) | CUDA |
| :--- | :---: | :---: | :---: | :---: |
| **Data Loading** | `0.028s` | `0.463s` (0.7%) | `0.014s` (0.0%) | `0.176s` (6.8%) |
| **Forward Pass** | `0.246s` | `12.560s` (19.7%) | `77.299s` (47.4%) | `0.656s` (25.3%) |
| **Loss Computation** | `0.181s` | `6.524s` (10.2%) | `0.018s` (0.0%) | `0.018s` (0.7%) |
| **Backward Pass** | `0.682s` | `16.163s` (25.4%) | `78.555s` (48.2%) | `0.798s` (30.8%) |
| **Weight Updates** | `0.272s` | `27.074s` (42.5%) | `5.445s` (3.3%) | `0.388s` (15.0%) |
| **Total** | **1.408s** | **63.7s** | **163.0s** | **2.6s** |

---

## Project Structure

- `nn_pytorch.py` — PyTorch implementation
- `nn_numpy.py` — NumPy implementation
- `nn_c.c` — C implementation
- `nn_cuda.cu` — CUDA implementation
- `data/` — MNIST dataset directory (ignored by git)

## Getting Started

### Python (PyTorch & NumPy)
```bash
python nn_pytorch.py
python nn_numpy.py
```

### C
```bash
gcc -Wall nn_c.c -o nn_c -lm && ./nn_c
```

### CUDA
```bash
nvcc nn_cuda.cu -o nn_cuda && ./nn_cuda
```
