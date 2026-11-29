# GPT-2 From Scratch: Tokenization to Text Generation

A step-by-step implementation of a GPT-2 (124M) language model in PyTorch, built from the ground up: tokenization, data sampling, embeddings, attention, the full transformer architecture, training-loss evaluation, decoding strategies, and loading OpenAI's pretrained weights to generate coherent text.

**Tech stack:** Python, PyTorch, tiktoken, NumPy, Matplotlib, TensorFlow (only to read OpenAI's checkpoint)

---
[![Open In Colab](https://colab.research.google.com/drive/1qq08-UizGrHCTEgMzlh74BHhl6QkX2Ad?usp=sharing)](https://colab.research.google.com/github/<username>/<repo>/blob/<branch>/path/to/notebook.ipynb)
## What's Inside

The notebook `GPT2_From_Scratch.ipynb` walks through the full pipeline in order.

### 1. Tokenization
- Regex-based word tokenizer with `encode` and `decode` (`SimpleTokenizerV1`).
- Special tokens `<|unk|>` and `<|endoftext|>` for unknown words and document boundaries (`SimpleTokenizerV2`).
- Byte Pair Encoding (BPE) with `tiktoken`'s GPT-2 tokenizer (vocabulary of 50,257), which handles unknown words by splitting them into subword units.

### 2. Data Sampling
- Sliding-window input/target pairs for next-token prediction.
- Custom PyTorch `Dataset` (`GPTDatasetV1`) and `DataLoader` with configurable context length, stride, and batch size.

### 3. Embeddings
- Token embeddings and absolute positional embeddings, summed to form the model's input representation.

### 4. Attention Mechanisms
Built up incrementally:
1. Simplified attention (dot-product scores, softmax, context vectors)
2. Self-attention with trainable query/key/value weights and scaled dot-product
3. Causal attention (masking future tokens)
4. Dropout on attention weights
5. Multi-head attention (wrapper version, then an efficient single-class version with weight splits)

### 5. GPT Architecture
- `LayerNorm`, `GELU`, `FeedForward`
- Shortcut (residual) connections, with a demonstration of how they fix vanishing gradients
- `TransformerBlock` (pre-LayerNorm) and the full `GPTModel` with 12 blocks
- Parameter counting and the effect of weight tying: about 163M parameters untied versus 124M tied, with a memory footprint of about 622 MB in float32

### 6. Text Generation and Evaluation
- Greedy decoding with `generate_text_simple`
- Cross-entropy loss and perplexity
- Train/validation loss on a small text corpus (Edith Wharton's *The Verdict*), a training loop, and loss plots (the training cells are included but commented out in the notebook)

### 7. Decoding Strategies
- Temperature scaling
- Top-k sampling
- A combined `generate` function with temperature, top-k, and early stopping on the end-of-text token

### 8. Saving and Loading Weights
- Saving and restoring `state_dict` for the model and optimizer.

### 9. Loading Pretrained OpenAI GPT-2 Weights
- Download of OpenAI's GPT-2 checkpoint files and conversion into a dictionary of NumPy arrays.
- Custom `load_weights_into_gpt` script that maps OpenAI's parameter layout onto the PyTorch model (splitting the fused QKV matrix, transposing weights, tying the output layer to the token embeddings), with shape checks via `assign`.
- Text generation with the pretrained model, which produces coherent text and so confirms the weights were mapped correctly.

## Key Observations
- Training on the small corpus makes the training loss fall sharply (from about 9.8 to 0.39 in the notebook's reported run), while the validation loss stays much higher (about 6.4). The model memorizes the tiny training set, which shows why large corpora and pretrained weights matter.
- Loading the pretrained weights gives fluent text without any training, and the generation step doubles as a correctness test for the weight-mapping code.

## Repository Structure

```
.
├── GPT2_From_Scratch.ipynb   # Full notebook
└── README.md
```

## Getting Started

### Requirements
```bash
pip install torch tiktoken numpy matplotlib tqdm requests tensorflow
```

### Data
The notebook uses `the-verdict.txt` (Edith Wharton's *The Verdict*, public domain). It reads the file from Google Drive at the path defined in the second cell. To run elsewhere, change `file_path` to a local path and skip the Drive-mount cell.

### Run
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
jupyter notebook GPT2_From_Scratch.ipynb
```
Run the cells from top to bottom. The pretrained GPT-2 weights are downloaded automatically.

## Acknowledgements
- Structure and explanations follow Sebastian Raschka's *Build a Large Language Model (From Scratch)*.
- GPT-2 weights released by OpenAI.
