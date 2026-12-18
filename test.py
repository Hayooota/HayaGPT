from pathlib import Path
from collections import defaultdict
import re
import random
import os
import json

dir = Path(__file__).parent

def load_text(filename):
    with open(dir / "data" / filename, "r", encoding="utf-8") as file:
        return file.read().lower()

haya_words = re.findall(r"\w+|[^\w\s]", load_text("notestoself.txt"))
hamilton_words = re.findall(r"\w+|[^\w\s]", load_text("hamilton.txt"))
god_words = re.findall(r"\w+|[^\w\s]", load_text("godofsmallthings.txt"))
dickinson_words = re.findall(r"\w+|[^\w\s]", load_text("emilydickinson.txt"))

influence = json.loads(os.environ.get("HAYAGPT_INFLUENCE", "{}"))

corpora = [(haya_words, influence.get("haya", 100) / (len(haya_words) - 1)),
           (hamilton_words, influence.get("lin", 0) / (len(hamilton_words) - 1)),
           (god_words, influence.get("roy", 0) / (len(god_words) - 1)),
           (dickinson_words, influence.get("dickinson", 0) / (len(dickinson_words) - 1))]

bigrams = defaultdict(lambda: defaultdict(float))
for words, weight in corpora:
    for i in range(len(words) - 1):
        current_word = words[i]
        next_word = words[i + 1]
        bigrams[current_word][next_word] += weight


probabilities = {}
for word, next_words in bigrams.items():
    total = sum(next_words.values())
    probabilities[word] = {}

    for next_word, count in next_words.items():
        probabilities[word][next_word] = count / total

def generate_poem(start_text = 'A', length=100):
    words = re.findall(r"\w+|[^\w\s]", start_text.lower())

    for _ in range(length - len(words)):
        current_word = words[-1]
        if current_word not in probabilities:
            break

        next_words = list(probabilities[current_word].keys())
        weights = list(probabilities[current_word].values())
        next_word = random.choices(next_words,weights=weights,k=1)[0]
        words.append(next_word)

    return " ".join(words)

poem = generate_poem('A', length=100)
print(re.sub(r'([.!?;:])\s*', r'\1\n', poem).strip())
