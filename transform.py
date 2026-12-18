
from pathlib import Path
import re
import math
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent

EMBEDDING_SIZE = 32
CONTEXT_LENGTH = 16
LAYERS = 25
BATCH_SIZE = 16
TRAINING_STEPS = 1000
LEARNING_RATE = 0.001


# Load and tokenize the poetry

with open(BASE_DIR / "data" / "notestoself.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

tokens = re.findall(r"\w+|[^\w\s]", text)

# Build the vocabulary and assign each token an ID
vocabulary = sorted(set(tokens))
word_to_id = {word: i for i, word in enumerate(vocabulary)}
id_to_word = {i: word for i, word in enumerate(vocabulary)}
vocab_size = len(vocabulary)

encoded = [word_to_id[word] for word in tokens]


# Prepare training data
data = torch.tensor(encoded, dtype=torch.long)


def get_batch(batch_size=BATCH_SIZE):
    x = []
    y = []

    for _ in range(batch_size):
        # Pick a random starting position
        start = torch.randint(0, len(data) - CONTEXT_LENGTH, (1,)).item()

        # Input: 16 consecutive tokens
        input_sequence = data[start:start + CONTEXT_LENGTH]

        # Target: the same sequence, shifted one token forward
        target_sequence = data[start + 1:start + CONTEXT_LENGTH + 1]

        x.append(input_sequence)
        y.append(target_sequence)

    return torch.stack(x), torch.stack(y)


# Self-attention layer

class SelfAttention(nn.Module):

    def __init__(self, embedding_size):
        super().__init__()

        self.embedding_size = embedding_size
        self.query = nn.Linear(embedding_size, embedding_size)
        self.key = nn.Linear(embedding_size, embedding_size)
        self.value = nn.Linear(embedding_size, embedding_size)
        self.output = nn.Linear(embedding_size, embedding_size)

    def forward(self, x):
        # Each token creates a query, key and value vector
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Compare queries and keys to calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale the scores to keep their values manageable
        scores = scores / math.sqrt(self.embedding_size)

        # Create a triangular mask so tokens cannot see the future
        sequence_length = x.shape[1]
        mask = torch.tril(torch.ones(sequence_length, sequence_length,
                                     device=x.device, dtype=torch.bool))

        scores = scores.masked_fill(~mask, float("-inf"))

        # Turn scores into probabilities
        attention_weights = torch.softmax(scores, dim=-1)

        # Use the probabilities to combine value vectors
        attended = attention_weights @ V

        return self.output(attended)


# Transformer block: attention + feed-forward network

class TransformerBlock(nn.Module):

    def __init__(self, embedding_size):
        super().__init__()

        self.attention = SelfAttention(embedding_size)
        self.norm1 = nn.LayerNorm(embedding_size)
        self.norm2 = nn.LayerNorm(embedding_size)

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.ReLU(),
            nn.Linear(4 * embedding_size, embedding_size)
        )

    def forward(self, x):
        # Normalize, apply attention, then add the original input back
        x = x + self.attention(self.norm1(x))

        # Normalize, apply the feed-forward network, then add the input back
        x = x + self.feed_forward(self.norm2(x))

        return x


# HayaGPT model

class HayaGPT(nn.Module):

    def __init__(self, vocab_size, embedding_size, context_length, layers):
        super().__init__()

        self.context_length = context_length

        # Give every token a learnable vector
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)

        # Give every position its own learnable vector
        self.position_embedding = nn.Embedding(context_length, embedding_size)

        # Stack multiple Transformer blocks
        self.transformer = nn.Sequential(*[
            TransformerBlock(embedding_size) for _ in range(layers)
        ])

        # Convert the final vectors into scores for every vocabulary token
        self.lm_head = nn.Linear(embedding_size, vocab_size)

    def forward(self, idx):
        # idx shape: (batch, sequence_length)
        batch_size, sequence_length = idx.shape

        token_vectors = self.token_embedding(idx)

        # Create a position ID for each token
        positions = torch.arange(sequence_length, device=idx.device)
        position_vectors = self.position_embedding(positions)

        # Combine token meaning and positional information
        x = token_vectors + position_vectors

        # Pass the vectors through all Transformer blocks
        x = self.transformer(x)

        # Predict a score (logit) for every possible next token
        logits = self.lm_head(x)

        return logits


# Initialize HayaGPT and its training tools

model = HayaGPT(vocab_size, EMBEDDING_SIZE, CONTEXT_LENGTH, LAYERS)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
loss_function = nn.CrossEntropyLoss()


# Train HayaGPT

model.train()

for step in range(TRAINING_STEPS):
    x, y = get_batch()

    # Predict the next token at every position
    logits = model(x)

    # Compare predictions against the actual next tokens
    loss = loss_function(logits.reshape(-1, vocab_size), y.reshape(-1))

    # Calculate gradients and update the model's parameters
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# Generate poetry
def generate_poem(prompt="what happens", length=100, temperature=0.8):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero!")

    model.eval()

    # Convert the prompt into token IDs
    prompt_tokens = re.findall(r"\w+|[^\w\s]", prompt.lower())
    unknown = [word for word in prompt_tokens if word not in word_to_id]

    if unknown:
        raise ValueError(f"Unknown words in prompt: {unknown}")

    ids = [word_to_id[word] for word in prompt_tokens]

    if not ids:
        raise ValueError("Please provide a starting prompt!")

    for _ in range(length):
        # The model can only look at the most recent 16 tokens
        context = ids[-CONTEXT_LENGTH:]
        x = torch.tensor([context], dtype=torch.long)

        # Generate predictions without calculating gradients
        with torch.no_grad():
            logits = model(x)

        # Take the predictions from the final position
        next_token_logits = logits[0, -1, :]

        # Temperature controls how random the predictions are
        next_token_logits = next_token_logits / temperature
        probabilities = torch.softmax(next_token_logits, dim=-1)

        # Randomly select the next token using those probabilities
        next_id = torch.multinomial(probabilities, num_samples=1).item()
        ids.append(next_id)

    # Convert token IDs back into words
    generated_tokens = [id_to_word[i] for i in ids]
    poem = " ".join(generated_tokens)

    # Fix punctuation spacing and add line breaks
    poem = re.sub(r"\s+([,.;:!?])", r"\1", poem)
    poem = re.sub(r"([.!?;:])\s*", r"\1\n", poem)

    return poem.strip()


#Print Poem
poem = generate_poem(prompt='The', length=100, temperature=0.8)
print(poem)
