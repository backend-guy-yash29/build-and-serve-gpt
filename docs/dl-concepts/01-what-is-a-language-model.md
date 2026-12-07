# 01 · What is a language model?

> **Goal of this page:** understand the one task every model in this project solves, "predict the next token", and how that single task gives you training data, a loss and text generation.
>
> **Time:** about 35 minutes. **Before this:** nothing. This is the starting point for the concepts track.

## The idea in plain English

A **language model** reads some text and answers one question:

> **What comes next?**

It doesn't give a single answer. It gives a **probability for every possible next piece of text**:

```text
Input:  "To be or not to b"
Output: 'e' 91%,  'u' 3%,  'a' 2%,  'r' 1%,  ...  (every character gets a probability)
```

That's all ChatGPT does too. It predicts one token, adds it to the text, and predicts again. Answering questions, writing code, translating: all of it comes from doing "predict the next token" extremely well, after training on a huge amount of text.

Every model in this project, **from the bigram model to GPT, does exactly this task.** What changes from phase to phase is **how much of the earlier text the model can use, and how cleverly.**

## An analogy

Your phone keyboard's word suggestions are a (small) language model. You type "see you", and it offers "tomorrow", "soon" and "later". It learned these from text it saw before. A large language model is the same idea, enormously scaled up, and good enough that its continuations read like real writing.

## Tokens: the pieces of text

A model can't read letters directly; it works with numbers. So we split text into **tokens** and give every distinct token an **id**.

| Kind of tokens | "hello world" becomes | Vocabulary size | Used in |
|---|---|---|---|
| **Characters** | `h e l l o ␣ w o r l d` (11 tokens) | tiny (65 for Shakespeare) | **Phases 1–5** of this project |
| Words | `hello`, `world` (2 tokens) | huge (every word, plus unknown words are a problem) | older systems |
| **Subwords (BPE)** | `hello`, `␣world` (often 1–2 tokens) | medium (about 50,000 for GPT-2) | **Phase 6**, and every modern LLM |

We start with **characters** because it's the simplest: no tokenizer training, a tiny vocabulary, and you can read exactly what the model sees. In Phase 6 we'll build a BPE tokenizer and see why real LLMs use subwords.

The **vocabulary** is the list of all possible tokens. Our character tokenizer, in [`data.py`](../../src/bsgpt/data.py), just collects every distinct character in the text:

```python
from bsgpt.data import CharTokenizer

tok = CharTokenizer.from_text("hello world")
print(tok.chars)  # the vocabulary, sorted
print(tok.vocab_size)
ids = tok.encode("hello")
print(ids)  # text -> numbers
print(tok.decode(ids))  # numbers -> text
```

```text
[' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']
8
[3, 2, 4, 4, 5]
hello
```

For all of TinyShakespeare (1,115,394 characters), the vocabulary is 65 characters: `\n`, space, punctuation, `3`, `A–Z` and `a–z`.

## Where the training data comes from: the text itself

Here's the neat part: **any text is already a pile of training examples.** You don't need anyone to label anything. Every position in the text is a question ("what comes after this?") whose answer is right there: it's the next character.

Take the 9 characters `First Cit` and look at how many examples they contain:

```text
given "F"         -> answer "i"
given "Fi"        -> answer "r"
given "Fir"       -> answer "s"
given "Firs"      -> answer "t"
given "First"     -> answer " "
given "First "    -> answer "C"
given "First C"   -> answer "i"
given "First Ci"  -> answer "t"
```

A chunk of `block_size + 1` characters gives `block_size` examples. In code, `x` is the chunk and `y` is the same chunk shifted one place to the left, so `y[t]` is the answer for "everything in `x` up to position `t`":

```python
import torch

text = "First Citizen"
tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text))

block_size = 8
x = data[:block_size]
y = data[1 : block_size + 1]
for t in range(block_size):
    context = tok.decode(x[: t + 1].tolist())
    target = tok.decode([y[t].item()])
    print(f"given {context!r:12} -> answer {target!r}")
```

```text
given 'F'          -> answer 'i'
given 'Fi'         -> answer 'r'
given 'Fir'        -> answer 's'
given 'Firs'       -> answer 't'
given 'First'      -> answer ' '
given 'First '     -> answer 'C'
given 'First C'    -> answer 'i'
given 'First Ci'   -> answer 't'
```

This is exactly what `get_batch()` produces, for several random chunks at once ([PyTorch doc 07](../pytorch/07-the-training-loop.md)).

> **`block_size` = the context length:** the most characters a model can look at to make one prediction. The bigram model only uses the last one, whatever the block size. An RNN can in principle use them all. GPT uses all of them, up to `block_size`. (ChatGPT-style models have context lengths of 100,000+ tokens.)

## How we measure a language model: loss

The model outputs a score (**logit**) for every token in the vocabulary. Softmax turns those into probabilities. The **loss** is how surprised the model was by the real next token: `-log(probability it gave the correct answer)`, averaged over all positions. This is **cross-entropy** ([PyTorch doc 06](../pytorch/06-loss-functions-and-optimizers.md)).

Numbers to know for our 65-character vocabulary:

| Loss | What it means |
|---|---|
| **4.17** (`ln 65`) | Pure guessing: every character equally likely |
| about **3.3** | Knows how common each character is (lots of `e` and spaces), but ignores context |
| **2.49** | Our trained bigram model: knows which character tends to follow which |
| lower | Models that use more context. We'll fill this in as we go |

A more intuitive way to read a loss is **perplexity** = `e^loss`. It's roughly "how many characters the model is choosing between, on average":

```python
import math

for name, loss in [("random guessing", 4.17), ("bigram", 2.49)]:
    print(f"{name:16s} loss {loss}  perplexity {math.exp(loss):.1f}")
```

```text
random guessing  loss 4.17  perplexity 64.7
bigram           loss 2.49  perplexity 12.1
```

The bigram model narrowed the choice from about 65 characters to about 12. Each later model in this project should shrink that number further.

## Generating text

Once trained, a language model writes text with a simple loop. It's the same for bigram and GPT, and it's in [`sampling.py`](../../src/bsgpt/sampling.py):

```text
start with some text (the "prompt"), e.g. "\n"
repeat:
    1. run the model on the text so far
    2. take the scores for the LAST position: the guess for the next character
    3. softmax: scores -> probabilities
    4. pick a character at random, using those probabilities
    5. add it to the end of the text
```

Why pick **at random** instead of always taking the most likely character? Always taking the top choice ("greedy" decoding) tends to get stuck in loops like `the the the the`. Sampling gives varied, more natural text.

Two settings shape the randomness:

- **Temperature.** Divide the scores by `T` before softmax. `T < 1` sharpens the probabilities, so the model sticks closer to safe, likely choices. `T > 1` flattens them, giving more surprising (and more error-prone) text.
- **Top-k.** Only allow the `k` most likely tokens; everything else gets probability 0.

```python
import torch.nn.functional as F

scores = torch.tensor([2.0, 1.0, 0.1])
for temperature in [0.5, 1.0, 2.0]:
    probs = F.softmax(scores / temperature, dim=-1)
    print(f"temperature {temperature}: {[round(p, 2) for p in probs.tolist()]}")
```

```text
temperature 0.5: [0.86, 0.12, 0.02]
temperature 1.0: [0.66, 0.24, 0.1]
temperature 2.0: [0.5, 0.3, 0.19]
```

## The road map: one task, better and better models

| Phase | Model | How it uses earlier text | Its weakness |
|---|---|---|---|
| 1 | **Bigram** | Only the last character | Can't use any context |
| 2 | **RNN** | Reads left to right, carrying a "memory" vector | Memory fades over long distances |
| 3 | **LSTM** | Memory with gates that decide what to keep and forget | Still reads one character at a time (slow), and squeezes everything into one vector |
| 4 | **LSTM + attention** | Can look back at all earlier positions directly | Still sequential underneath |
| 5 | **Transformer (GPT)** | Attention only: every position looks at every earlier one, in parallel | Cost grows with context length (handled later with a KV cache) |
| 6 | **GPT + BPE tokens** | Same, with subword tokens | — |

The interface never changes: `logits, loss = model(idx, targets)`. That's why one training loop, one `generate()` function and, later, one server work for all of them.

## Common beginner misunderstandings

- **"The model looks up answers in its training text."** No. It learns *patterns* from the text into its weights, then generates new text from them. The bigram model has only 4,225 numbers; it can't store 1 million characters.
- **"Lower loss is always better."** Only on **validation** data. Low training loss with high validation loss means memorising (overfitting).
- **"Temperature makes the model smarter or dumber."** It doesn't change the model at all; it only changes how we *pick* from its predictions.

## Exercise

1. How many training examples are in one chunk with `block_size = 8`? In a whole batch with `batch_size = 32`?
2. A model has a loss of `1.5` on our data. What's its perplexity? Is it better or worse than the bigram model?
3. Run the bigram model with different temperatures and compare the text:
   ```bash
   uv run python -m bsgpt.sample checkpoints/bigram.pt --temperature 0.5 --seed 1
   uv run python -m bsgpt.sample checkpoints/bigram.pt --temperature 1.5 --seed 1
   ```
   What do you notice?

<details>
<summary>Answers</summary>

1. 8 examples per chunk, so `8 × 32 = 256` per batch.
2. `e^1.5 ≈ 4.5`. Much better than the bigram's 12: it's choosing between about 4–5 characters on average instead of 12.
3. At `0.5` you'll see lots of common patterns repeated (spaces, `the`, `e`), making it more "word-shaped" but repetitive. At `1.5` it's close to gibberish: rare characters and odd capital letters everywhere.

</details>

## Where this is used in our project

- [`data.py`](../../src/bsgpt/data.py): `CharTokenizer` (tokens and vocabulary) and `get_batch` (examples from the text).
- [`sampling.py`](../../src/bsgpt/sampling.py): the generation loop, temperature and top-k.
- [`models/__init__.py`](../../src/bsgpt/models/__init__.py): the shared `logits, loss = model(idx, targets)` contract.

**Next:** [02 · The bigram model](02-the-bigram-model.md)
