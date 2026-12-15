import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import IterableDataset

TOKENIZER = Tokenizer.from_file(str(Path(__file__).resolve().parents[1] / 'model/tokenizer.json'))
PAD, BOS, EOS = 0, 1, 2
IGNORE = -100


def encode(text):
    return TOKENIZER.encode(text, add_special_tokens=False).ids


def header(role):
    return [BOS] + encode(role + '\n')


def chat_prompt(prompt):
    return header('user') + encode(prompt) + [EOS] + encode('\n') + header('assistant')


def example(row, length):
    if 'text' in row:
        ids = [BOS] + encode(row['text']) + [EOS]
        labels = ids.copy()
    else:
        ids, labels = [], []
        for message in row['conversations']:
            role = message['role']
            prefix = header(role)
            body = encode(message['content']) + [EOS]
            newline = encode('\n')
            ids.extend(prefix + body + newline)
            labels.extend([IGNORE] * len(prefix))
            labels.extend(body if role == 'assistant' else [IGNORE] * len(body))
            labels.extend([IGNORE] * len(newline))
            if len(ids) > length:
                break
    # Shift exactly once: input at t predicts the label at t+1.
    targets = labels[1:length + 1]
    return torch.tensor(ids[:len(targets)]), torch.tensor(targets)


class JsonLines(IterableDataset):
    def __init__(self, path, length):
        self.path = path
        self.length = length

    def __iter__(self):
        with open(self.path, encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    x, y = example(json.loads(line), self.length)
                    if (y != IGNORE).any():
                        yield x, y


def collate(batch):
    inputs, targets = zip(*batch)
    return (pad_sequence(inputs, batch_first=True, padding_value=PAD),
            pad_sequence(targets, batch_first=True, padding_value=IGNORE))
