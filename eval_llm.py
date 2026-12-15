import argparse

import torch

from dataset.lm_dataset import BOS, EOS, PAD, TOKENIZER, chat_prompt, encode
from model.model_soma import load_model


@torch.inference_mode()
def generate(model, ids, limit, temperature):
    device = model.embedding.weight.device
    tokens = torch.tensor([ids], device=device)
    state = None
    output = []
    for _ in range(limit):
        logits, state, _ = model(tokens, state)
        scores = logits[:, -1]
        scores[:, [PAD, BOS]] = -torch.inf
        if temperature == 0:
            tokens = scores.argmax(dim=-1, keepdim=True)
        else:
            tokens = torch.multinomial((scores / temperature).softmax(dim=-1), 1)
        token = tokens.item()
        if token == EOS:
            break
        output.append(token)
    return TOKENIZER.decode(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='out/soma.pt')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--chat', action='store_true')
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error('temperature must be nonnegative')
    model = load_model(args.model, args.device).eval()
    ids = chat_prompt(args.prompt) if args.chat else [BOS] + encode(args.prompt)
    print(generate(model, ids, args.limit, args.temperature))


if __name__ == '__main__':
    main()
