# llama2-go

A pure Go implementation of [Llama 2](https://ai.meta.com/llama/) inference, ported from [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy.

## Features

- Pure Go implementation with no external dependencies
- Supports Llama 2 model inference
- BPE tokenizer
- Multiple sampling strategies (greedy, top-p/nucleus sampling)
- Generate and chat modes
- Compatible with llama2.c model format

## Quick Start

```bash
# Build
go build -o llama2-go .

# Download model files (tokenizer + stories15M)
./download.sh

# Run inference
./llama2-go stories15M.bin -i "Once upon a time"
```

## Building

```bash
go build -o llama2-go .
```

## Downloading Models

Use the provided download script to fetch model files:

```bash
# Download tokenizer and stories15M.bin to current directory
./download.sh

# Download to a specific directory
./download.sh ./models

# Download only a specific model
./download.sh . tokenizer    # tokenizer.bin only
./download.sh . 15m          # stories15M.bin (60MB)
./download.sh . 42m          # stories42M.bin (168MB)
./download.sh . 110m         # stories110M.bin (440MB)
```

The script downloads to a temporary file first, then renames atomically to ensure file integrity.

## Usage

```bash
./llama2-go <checkpoint> [options]
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-t <float>` | Temperature in [0, inf]. 0 = greedy/deterministic | 1.0 |
| `-p <float>` | Top-p value in nucleus sampling [0, 1] | 0.9 |
| `-s <int>` | Random seed | time-based |
| `-n <int>` | Number of steps to run. 0 = max_seq_len | 256 |
| `-i <string>` | Input prompt | (empty) |
| `-z <string>` | Path to tokenizer file | tokenizer.bin |
| `-m <string>` | Mode: generate or chat | generate |
| `-y <string>` | System prompt (chat mode only) | (empty) |

### Examples

**Generate text with a prompt:**
```bash
./llama2-go stories15M.bin -z tokenizer.bin -i "Once upon a time" -n 100
```

**Generate with lower temperature (more deterministic):**
```bash
./llama2-go stories15M.bin -z tokenizer.bin -i "The quick brown fox" -t 0.5 -n 100
```

**Chat mode:**
```bash
./llama2-go llama2_7b_chat.bin -z tokenizer.bin -m chat
```

**Chat mode with system prompt:**
```bash
./llama2-go llama2_7b_chat.bin -z tokenizer.bin -m chat -y "You are a helpful assistant."
```

## Project Structure

```
llama2-go/
├── main.go          # CLI entry point and argument parsing
├── transformer.go   # Transformer model, weights, and forward pass
├── tokenizer.go     # BPE tokenizer implementation
├── sampler.go       # Sampling strategies (argmax, top-p)
├── generate.go      # Text generation and chat loops
├── download.sh      # Model download script
├── go.mod           # Go module file
└── README.md        # This file
```

## Implementation Details

### Transformer Architecture

- RMSNorm for layer normalization
- Rotary Position Embeddings (RoPE)
- Grouped Query Attention (GQA) support
- SwiGLU activation in feed-forward layers

### Sampling Methods

- **Greedy (temperature=0)**: Always pick the highest probability token
- **Temperature sampling**: Scale logits by temperature before softmax
- **Top-p (nucleus) sampling**: Sample from the smallest set of tokens whose cumulative probability exceeds p

## Performance

On Apple M1, achieves approximately 90 tokens/second with the stories15M model.

## License

MIT License - Same as the original llama2.c project.

## Acknowledgments

- [Andrej Karpathy](https://github.com/karpathy) for the original llama2.c implementation
- [Meta AI](https://ai.meta.com/) for releasing Llama 2
