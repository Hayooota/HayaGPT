from pathlib import Path
from collections import Counter
import re
import math
import random
import torch
import torch.nn as nn
import os
import json


BASE_DIR = Path(__file__).resolve().parent

#explain this:
EMBEDDING_SIZE = 32
LAYERS = 10
LEARNING_RATE = 0.001

# Each corpus has its own sampling weight.
influence = json.loads(os.environ.get("HAYAGPT_INFLUENCE", "{}"))

corpus = [("notestoself.txt", influence.get("haya", 100)),
          ("hamilton.txt", influence.get("lin", 0)),
          ("godofsmallthings.txt", influence.get("roy", 0)),
          ("emilydickinson.txt", influence.get("dickinson", 0))]
corpora = []

for filename, weight in corpus:

    filepath = BASE_DIR / "data" / filename
    with open(filepath, "r", encoding="utf-8") as file:
        text = file.read()

    words = re.findall(r"\w+|[^\w\s]", text.lower())
    corpora.append({"name": filename,
                    "weight": weight,
                    "words": words})


all_words = []

for corpse in corpora:
    all_words.extend(corpse["words"])

vocabulary = sorted(set(all_words))
word_to_id = {word: i for i, word in enumerate(vocabulary)}
id_to_word = {i: word for i, word in enumerate(vocabulary)}
vocab_size = len(vocabulary)

# Convert every corpus into token IDs

sampling_weights = []
for corpse in corpora:
    corpse["encoded"] = [word_to_id[word] for word in corpse["words"]]
    corpse["number_of_windows"] = len(corpse["encoded"]) - 16
    sampling_weights.append(corpse["weight"]*corpse["number_of_windows"])


def get_batch(batch_size=16):
    x = []
    y = []

    for _ in range(batch_size):
        corpus_index = random.choices(
                       range(len(corpora)),
                       weights=sampling_weights,
                       k=1)[0]

        sequence = corpora[corpus_index]["encoded"]

        # Choose a random position in that corpus
        start = random.randrange(
            len(sequence) - 16
        )

        # Input sequence
        input_sequence = sequence[start:start + 16]

        # Same sequence shifted one token forward
        target_sequence = sequence[start + 1:start + 17]

        x.append(torch.tensor(input_sequence))
        y.append(torch.tensor(target_sequence))

    return torch.stack(x), torch.stack(y)


class SelfAttention(nn.Module):

    def __init__(self, embedding_size):
        super().__init__()

        self.embedding_size = embedding_size
        self.query = nn.Linear(embedding_size, embedding_size)
        self.key = nn.Linear(embedding_size, embedding_size)
        self.value = nn.Linear(embedding_size, embedding_size)
        self.output = nn.Linear(embedding_size, embedding_size)

    def forward(self, x):
        # x: (batch, sequence, embedding_size)

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale the scores
        scores = scores / math.sqrt(self.embedding_size)

        # Create a causal mask
        sequence_length = x.shape[1]

        mask = torch.tril(
            torch.ones(sequence_length,
                       sequence_length,
                       device=x.device,
                       dtype=torch.bool))

        # Prevent tokens from seeing future tokens
        scores = scores.masked_fill(~mask,float("-inf"))

        # Convert scores into probabilities
        attention_weights = torch.softmax(scores, dim=-1)

        # Weighted combination of Value vectors
        attended = attention_weights @ V
        return self.output(attended)

class TransformerBlock(nn.Module):

    def __init__(self, embedding_size):
        super().__init__()

        self.attention = SelfAttention(embedding_size)

        self.norm1 = nn.LayerNorm(embedding_size)
        self.norm2 = nn.LayerNorm(embedding_size)

        self.feed_forward = nn.Sequential(

            nn.Linear(
                embedding_size,
                4 * embedding_size
            ),

            nn.ReLU(),

            nn.Linear(
                4 * embedding_size,
                embedding_size
            )
        )

    def forward(self, x):
        # Self-attention + residual connection
        x = x + self.attention(self.norm1(x))
        # Feed-forward + residual connection
        x = x + self.feed_forward(self.norm2(x))
        return x


class HayaGPT(nn.Module):

    def __init__(self, vocab_size, embedding_size, context_length,layers):
        
        super().__init__()

        self.context_length = context_length

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_size
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            context_length,
            embedding_size
        )

        # Multiple Transformer blocks
        self.transformer = nn.Sequential(*[
                TransformerBlock(embedding_size)
                for _ in range(LAYERS)])
        self.lm_head = nn.Linear(
            embedding_size,
            vocab_size
        )

    def forward(self, idx):
        batch_size, sequence_length = idx.shape
        token_vectors = self.token_embedding(idx)

        # Position IDs
        positions = torch.arange(sequence_length, device=idx.device)

        # Positional embeddings
        position_vectors = self.position_embedding(positions)

        # Combine token and positional information
        x = token_vectors + position_vectors

        # Pass through all Transformer blocks
        x = self.transformer(x)

        # Predict scores for every vocabulary token
        logits = self.lm_head(x)

        return logits

model = HayaGPT(vocab_size=vocab_size,
                embedding_size=EMBEDDING_SIZE,
                context_length=16,
                layers=LAYERS)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

loss_function = nn.CrossEntropyLoss()
model.train()

for step in range(1000):
    # Get a weighted batch
    x, y = get_batch()

    # Forward pass
    logits = model(x)

    # Calculate prediction error
    loss = loss_function(logits.reshape(-1, vocab_size), y.reshape(-1))

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update model weights
    optimizer.step()


def generate_poem(prompt="once upon a time", max_tokens=100, temperature=0.8):
    model.eval()
    prompt_tokens =  re.findall(r"\w+|[^\w\s]", prompt.lower())
    unknown = [word for word in prompt_tokens if word not in word_to_id]

    if unknown:
        raise ValueError(
            f"Unknown words in prompt: {unknown}")

    ids = [word_to_id[word] for word in prompt_tokens]

    # Generate one token at a time
    for _ in range(max_tokens):
        # Keep the most recent context
        context = ids[-16:]
        x = torch.tensor([context], dtype=torch.long)

        with torch.no_grad():
            logits = model(x)

        # Get predictions at the final position
        next_token_logits = logits[0, -1, :]

        # Adjust randomness
        next_token_logits = next_token_logits / temperature

        # Convert scores into probabilities
        probabilities = torch.softmax(next_token_logits, dim=-1)

        # Sample the next token
        next_id = torch.multinomial(probabilities, num_samples=1).item()
        ids.append(next_id)

    # Convert token IDs back into words
    generated_tokens = [id_to_word[i] for i in ids]

    # Reconstruct text
    poem = " ".join(generated_tokens)
    poem = re.sub(r"\s+([,.;:!?])", r"\1",poem)
    poem = re.sub(r"([.!?;:])\s*", r"\1\n", poem)
    return poem.strip()


poem = generate_poem(prompt='the',
                     max_tokens=200,
                     temperature=0.8)
print(poem)
