import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import nltk

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

nltk.download('wordnet')

def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation
    # Format: {"text": "", "label": 0}


    text = example["text"]

    # Introduce synonyms
    # words = text.split(' ')
    # new_words = []
    # for word in words:
    #     if random.random() < 0.01:
    #         new_words.append(get_synonym_candidate(word))
    #     else:
    #         new_words.append(word)

    # text = ' '.join(new_words)
    # return example

    # Introduce typos
    new_text = []

    for id, letter in enumerate(text):
        if random.random() < 0.08:
            new_text.append(get_typo_candidate(letter))
        else:
            new_text.append(letter)

    example["text"] = ''.join(new_text)

    ##### YOUR CODE ENDS HERE ######

    return example

ALL_NEIGHBORS = {
    'a': 'qwsxz',
    'b': 'vghn',
    'c': 'xdfv',
    'd': 'erfcxs',
    'e': 'wrsdf',
    'f': 'rtgvcd',
    'g': 'tyhbvf',
    'h': 'yunjbg',
    'i': 'uojkl',
    'j': 'uiknhm',
    'k': 'iolmj',
    'l': 'opk',
    'm': 'njk',
    'n': 'bhjm',
    'o': 'iplk',
    'p': 'ol',
    'q': 'wa',
    'r': 'etdf',
    's': 'wedxza',
    't': 'ryfg',
    'u': 'yihj',
    'v': 'cfgb',
    'w': 'qase',
    'x': 'zsdc',
    'y': 'tugh',
    'z': 'asx',
    ' ': ' '
}
    
def get_typo_candidate(letter):
    key = letter.lower()
    if key not in ALL_NEIGHBORS:
        return letter
    neighbor = random.choice(ALL_NEIGHBORS[key])
    return neighbor.upper() if letter.isupper() else neighbor


def get_synonym_candidate(word):
    synsets = wordnet.synsets(word)
    if not synsets:
        return word
        
    synonyms = [
        lemma.name().replace('_', ' ')
        for synset in synsets
        for lemma in synset.lemmas()
        if lemma.name().lower() != word.lower()
    ]
    
    return random.choice(synonyms) if synonyms else word