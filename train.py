from collections import defaultdict
import random
import re

with open('data/notestoself.txt', 'r', encoding='utf-8') as notes:
    text = notes.read()

words = re.findall(r"\w+|[^\w\s]", text.lower())
bigrams = defaultdict(lambda: defaultdict(int))

for i in range(len(words) - 1):
    current_word = words[i]
    next_word = words[i + 1]
    bigrams[current_word][next_word] += 1

probabilities = {}

for word, next_words in bigrams.items():
    total = sum(next_words.values())
    probabilities[word] = {}

    for next_word, count in next_words.items():
        probabilities[word][next_word] = count / total

sample = "The"
length = 50

for _ in range(length - len(sample.split())):

    current_word = sample.split()[-1].lower()
    if current_word not in probabilities:
        break

    next_words = list(probabilities[current_word].keys())
    weights = list(probabilities[current_word].values())
    next_word = random.choices(
        next_words,
        weights=weights,
        k=1)[0]

    sample += " " + next_word

print(sample)
