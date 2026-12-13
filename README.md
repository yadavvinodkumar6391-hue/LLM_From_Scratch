
# GPT-2 Large Language Model Development and Fine-Tuning

## 1. Project Overview

This project implements a GPT-2 Large Language Model (LLM)
architecture from scratch using PyTorch and demonstrates
its application to language modeling, autoregressive text
generation, text classification, and instruction fine-tuning.

The project covers the complete LLM development pipeline,
starting from text tokenization and input embeddings to
Transformer architecture implementation, pretrained weight
loading, and supervised fine-tuning.

Two downstream applications are implemented:

- SMS spam classification using GPT-2 Small (124M parameters).
- Instruction fine-tuning using GPT-2 Medium (355M parameters).

## 2. Project Objectives

- Understand the internal architecture of Large Language Models.
- Implement tokenization and sliding-window data sampling.
- Implement causal multi-head self-attention from scratch.
- Develop a complete GPT-2 Transformer architecture.
- Implement autoregressive next-token generation.
- Load pretrained GPT-2 weights for transfer learning.
- Fine-tune GPT-2 for SMS spam classification.
- Perform supervised instruction fine-tuning.
- Evaluate model performance using accuracy and cross-entropy loss.

## 3. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Tiktoken | GPT-2 tokenization |
| NumPy | Numerical computation |
| Pandas | Dataset preprocessing |
| Matplotlib | Performance visualization |
| GPT-2 | Large Language Model architecture |
| AdamW | Model optimization |
| Google Colab | GPU-based development environment |

## 4. Project Architecture

```mermaid
flowchart TD
    A[Raw Text Dataset] --> B[Tokenization]
    B --> C[Sliding Window Data Sampling]
    C --> D[Token Embeddings]
    C --> E[Positional Embeddings]
    D --> F[Input Representation]
    E --> F
    F --> G[Transformer Blocks]
    G --> H[Final Layer Normalization]
    H --> I[Output Logits]
    I --> J[Next Token Prediction]
    G --> K[Load Pretrained GPT-2 Weights]
    K --> L[Classification Fine-Tuning]
    K --> M[Instruction Fine-Tuning]
    L --> N[Spam Classification]
    M --> O[Instruction Response Generation]
    N --> P[Model Evaluation]
    O --> P
```

## 5. Text Tokenization and Data Preparation

### 5.1 Tokenization

Text is converted into numerical token IDs using tokenization.

The project explores text tokenization and uses the GPT-2
tokenizer provided by the Tiktoken library.

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = "Large Language Models"

token_ids = tokenizer.encode(text)

decoded_text = tokenizer.decode(token_ids)

print(token_ids)
print(decoded_text)
```

### 5.2 Sliding Window Data Sampling

A sliding-window approach is implemented to create input
and target sequences for next-token prediction.

Example:

Input sequence:

    [Token1, Token2, Token3, Token4]

Target sequence:

    [Token2, Token3, Token4, Token5]

The target sequence is shifted by one token relative to
the input sequence.

PyTorch Dataset and DataLoader are used to organize
training samples into batches.

### 5.3 Token and Positional Embeddings

Token embeddings convert token IDs into dense numerical
vectors.

Positional embeddings provide information about the
position of each token within the input sequence.

The final input representation is:

$$
X = E_{token} + E_{position}
$$

## 6. GPT-2 Transformer Architecture

The GPT-2 architecture is implemented using custom
PyTorch modules.

### Main Components

| Component | Function |
|-----------|----------|
| LayerNorm | Normalizes hidden representations |
| GELU | Nonlinear activation function |
| FeedForward | Position-wise feed-forward network |
| MultiHeadAttention | Causal self-attention |
| TransformerBlock | Attention and feed-forward processing |
| GPTModel | Complete GPT-2 architecture |

### 6.1 Causal Self-Attention

Self-attention allows each token to attend to relevant
tokens within the input sequence.

The scaled dot-product attention mechanism is:

$$
Attention(Q,K,V) =
softmax\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
$$

Where:

- Q represents query vectors.
- K represents key vectors.
- V represents value vectors.
- d_k represents the attention head dimension.
- M represents the causal attention mask.

The causal mask prevents tokens from accessing future
tokens during autoregressive language modeling.

### 6.2 Multi-Head Attention

Multi-head attention divides the embedding representation
into multiple attention heads.

Each head independently learns different relationships
between tokens.

The outputs of all attention heads are concatenated
and passed through an output projection layer.

### 6.3 Transformer Block

Each Transformer block contains:

- Layer normalization.
- Causal multi-head self-attention.
- Residual connections.
- Feed-forward neural network.
- GELU activation.
- Dropout.

### 6.4 GPT Model Architecture

```mermaid
flowchart TD
    A[Input Token IDs] --> B[Token Embedding]
    A --> C[Positional Embedding]
    B --> D[Combined Embeddings]
    C --> D
    D --> E[Dropout]
    E --> F[Transformer Blocks]
    F --> G[Final Layer Normalization]
    G --> H[Linear Output Layer]
    H --> I[Vocabulary Logits]
    I --> J[Next Token Selection]
```

## 7. Model Configurations

The implementation supports multiple GPT-2 configurations.

| Configuration | Parameters | Embedding Dimension | Layers | Attention Heads |
|---------------|------------|---------------------|--------|-----------------|
| GPT-2 Small | 124M | 768 | 12 | 12 |
| GPT-2 Medium | 355M | 1024 | 24 | 16 |
| GPT-2 Large | 774M | 1280 | 36 | 20 |
| GPT-2 XL | 1558M | 1600 | 48 | 25 |

Common pretrained model settings:

| Parameter | Value |
|-----------|-------|
| Vocabulary size | 50,257 |
| Context length | 1,024 tokens |
| QKV bias | True |
| Dropout rate | 0.0 |

GPT-2 Small is used for classification fine-tuning,
while GPT-2 Medium is used for instruction fine-tuning.

## 8. Language Modeling and Text Generation

The model predicts the probability distribution of the
next token given previously observed tokens.

$$
P(x_1,\ldots,x_T)=
\prod_{t=1}^{T}P(x_t|x_1,\ldots,x_{t-1})
$$

The output logits are converted into probabilities
using the softmax function.

### Generation Strategies

#### Greedy Decoding

Selects the token with the highest predicted probability.

#### Temperature Sampling

Controls the randomness of generated tokens.

$$
P_i=\frac{\exp(z_i/T)}
{\sum_j\exp(z_j/T)}
$$

Lower temperatures produce more deterministic outputs,
while higher temperatures increase randomness.

#### Top-K Sampling

Restricts token selection to the K tokens with the
highest predicted logits.

#### End-of-Sequence Handling

Stops generation when the end-of-text token is generated
or the maximum generation length is reached.

## 9. Loading Pretrained GPT-2 Weights

Pretrained GPT-2 parameters are loaded into the custom
Transformer architecture.

The loaded parameters include:

- Token embeddings.
- Positional embeddings.
- Query, key and value projection weights.
- Attention output projections.
- Feed-forward network parameters.
- Layer normalization parameters.
- Output layer weights.

This enables transfer learning without pretraining the
entire model on a large text corpus.

## 10. SMS Spam Classification

### 10.1 Problem Statement

The objective is to classify SMS messages into two categories:

- Ham: Legitimate messages.
- Spam: Unwanted or promotional messages.

### 10.2 Methodology

- Prepare and balance the SMS classification dataset.
- Split the dataset into training, validation and test sets.
- Tokenize and pad SMS messages.
- Load pretrained GPT-2 Small weights.
- Replace the language modeling output head with a
  binary classification head.
- Fine-tune selected model parameters.
- Evaluate classification accuracy.

### 10.3 Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | GPT-2 Small |
| Parameters | 124M base model |
| Number of classes | 2 |
| Optimizer | AdamW |
| Learning rate | 0.00005 |
| Weight decay | 0.1 |
| Training epochs | 5 |
| Loss function | Cross-entropy loss |

### 10.4 Classification Results

| Dataset | Before Fine-Tuning | After Fine-Tuning |
|---------|-------------------|-------------------|
| Training | 46.25% | 97.21% |
| Validation | 45.00% | 97.32% |
| Test | 48.75% | 95.67% |

The fine-tuned model achieved a test accuracy of 95.67%,
demonstrating the effectiveness of transfer learning
for text classification.

Test accuracy improvement: 46.92 percentage points.

## 11. Instruction Fine-Tuning

### 11.1 Objective

Instruction fine-tuning adapts a pretrained language model
to generate responses that appropriately follow
natural language instructions.

### 11.2 Instruction Dataset

The dataset contains instruction, input and output fields.

Example:

```json
{
    "instruction": "Convert the sentence into passive voice.",
    "input": "The chef cooks the meal.",
    "output": "The meal is cooked by the chef."
}
```

The dataset is formatted into an Alpaca-style instruction
template.

```text
Below is an instruction that describes a task.
Write a response that appropriately completes the request.

### Instruction:
Convert the sentence into passive voice.

### Input:
The chef cooks the meal.

### Response:
The meal is cooked by the chef.
```

### 11.3 Dataset Split

| Dataset | Percentage | Samples |
|---------|------------|---------|
| Training | 85% | 935 |
| Validation | 5% | 55 |
| Testing | 10% | 110 |
| Total | 100% | 1,100 |

### 11.4 Instruction Fine-Tuning Pipeline

```mermaid
flowchart TD
    A[Instruction Dataset] --> B[Alpaca Formatting]
    B --> C[Dataset Splitting]
    C --> D[Tokenization]
    D --> E[Dynamic Batch Padding]
    E --> F[Target Token Masking]
    F --> G[Pretrained GPT-2 Medium]
    G --> H[Supervised Fine-Tuning]
    H --> I[Response Generation]
    I --> J[Model Evaluation]
```

### 11.5 Dynamic Padding and Target Masking

A custom collate function organizes instruction samples
into batches of compatible sequence lengths.

Padding targets are masked using an ignore index of -100
so that ignored positions do not contribute to the
cross-entropy loss.

### 11.6 Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | GPT-2 Medium |
| Parameters | 355M |
| Embedding dimension | 1,024 |
| Transformer layers | 24 |
| Attention heads | 16 |
| Vocabulary size | 50,257 |
| Context length | 1,024 |
| Optimizer | AdamW |
| Learning rate | 0.00005 |
| Weight decay | 0.1 |
| Training epochs | 1 |
| Loss function | Cross-entropy loss |

### 11.7 Instruction Fine-Tuning Results

| Evaluation Metric | Initial Loss | Final Recorded Loss | Reduction |
|-------------------|--------------|---------------------|-----------|
| Training Loss | 3.826 | 0.508 | 86.72% |
| Validation Loss | 3.762 | 0.663 | 82.38% |

The reduction in training and validation losses
demonstrates improved next-token prediction performance
on the instruction dataset.

Loss reduction does not directly represent instruction
following accuracy or factual correctness.

## 12. Model Evaluation

The project evaluates different stages of LLM development
using the following metrics:

### Cross-Entropy Loss

Measures the difference between predicted token
probabilities and target tokens.

$$
L=-\frac{1}{N}\sum_{i=1}^{N}\log P(y_i)
$$

Ignored target positions are excluded from the loss.

### Classification Accuracy

Measures the proportion of correctly classified messages.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

### Qualitative Response Evaluation

Generated instruction responses can be compared with
reference responses to assess:

- Instruction adherence.
- Response relevance.
- Text coherence.
- Factual correctness.
- Response completeness.

## 13. Key Achievements

- Implemented GPT-2 Transformer architecture from scratch.
- Implemented causal multi-head self-attention using PyTorch.
- Developed tokenization and autoregressive generation pipelines.
- Implemented greedy decoding, temperature sampling and
  Top-K sampling.
- Integrated pretrained GPT-2 weights into a custom architecture.
- Achieved 95.67% test accuracy on SMS spam classification.
- Improved classification test accuracy by 46.92 percentage points.
- Performed instruction fine-tuning of GPT-2 Medium.
- Reduced training loss by approximately 86.72%.
- Reduced validation loss by approximately 82.38%.

## 14. Repository Structure

Suggested repository organization:

```text
GPT2-LLM-Development/
|
|-- Tokenizer.ipynb
|-- README.md
|-- requirements.txt
|
|-- datasets/
|   |-- SMS classification dataset
|   |-- Instruction dataset
|
|-- models/
|   |-- gpt_model.py
|   |-- config.json
|
|-- results/
    |-- Training loss plots
    |-- Validation loss plots
    |-- Classification accuracy plots
```

Large model checkpoints should be stored separately
using Google Drive, Hugging Face Hub or Git LFS.

## 15. Installation and Execution

### Step 1: Install Dependencies

```bash
pip install torch numpy pandas matplotlib tiktoken tqdm jupyter
```

### Step 2: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 3: Open the Notebook

Open Tokenizer.ipynb and execute the cells sequentially.

Alternatively, upload the notebook to Google Colab
and enable a GPU runtime.

### Step 4: Run the Implementation

Execute the notebook sections in the following order:

1. Text tokenization.
2. Sliding-window data preparation.
3. Token and positional embeddings.
4. Self-attention implementation.
5. Multi-head attention implementation.
6. GPT-2 Transformer architecture.
7. Language modeling and text generation.
8. Pretrained GPT-2 weight loading.
9. SMS classification fine-tuning.
10. Instruction fine-tuning.
11. Model evaluation.

Internet access is required for downloading external
datasets, pretrained weights and supporting modules.

## 16. Limitations

- GPT-2 has a limited context window of 1,024 tokens
  in the pretrained configurations used here.
- The model may generate inaccurate or repetitive responses.
- Instruction fine-tuning is performed on a relatively
  small dataset.
- Training and inference require significant computational
  resources for larger model configurations.
- Lower language modeling loss does not guarantee
  factual correctness.
- The entire 355M-parameter model was not pretrained
  from scratch; pretrained weights were reused.

## 17. Future Scope

- Integrate Retrieval-Augmented Generation (RAG).
- Implement parameter-efficient fine-tuning using LoRA.
- Explore quantization and QLoRA.
- Implement KV caching for efficient token generation.
- Fine-tune on larger domain-specific instruction datasets.
- Evaluate responses using semantic similarity and
  human evaluation.
- Develop domain-specific customer support chatbots.
- Deploy the model using FastAPI or Streamlit.
- Explore preference optimization techniques such as DPO.

## 18. References and Acknowledgements

- Build a Large Language Model (From Scratch),
  Sebastian Raschka.
  https://github.com/rasbt/LLMs-from-scratch

- Attention Is All You Need, Vaswani et al., 2017.
  https://arxiv.org/abs/1706.03762

- OpenAI GPT-2.
  https://github.com/openai/gpt-2

- PyTorch Documentation.
  https://pytorch.org/docs/stable/

- Tiktoken.
  https://github.com/openai/tiktoken

This project follows an educational implementation of
GPT-2 and uses publicly available pretrained weights
and supporting resources.

## 19. Author

**Vinod Kumar Yadav**

M.Tech in Computer Science
Indian Statistical Institute (ISI), Kolkata

Research Interests:
Data Science, Machine Learning, Deep Learning,
Natural Language Processing, Generative AI and LLMs.
