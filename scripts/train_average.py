import torch
import torch.nn.functional as F
from hunch.tokenizer.char import CharTokenizer
from hunch.model.average import AverageModel

torch.manual_seed(0)
text = open("data_sample.txt").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))

BATCH, CHUNK, WIDTH, LR = 32, 32, 32, 1.0

def get_batch():
    starts = torch.randint(0, len(data) - CHUNK - 1, (BATCH,))
    x = torch.stack([data[s:s + CHUNK] for s in starts])
    y = torch.stack([data[s + 1:s + CHUNK + 1] for s in starts])   # shifted by one
    return x, y

model = AverageModel(tok.vocab_size, WIDTH)
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}\n")

for step in range(3001):
    x, y = get_batch()
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= LR * p.grad
            p.grad.zero_()
    if step in (0, 500, 1000, 2000, 3000):
        print(f"step {step:>5}   loss {loss.item():.3f}")

print(f"\none-letter model's best possible: 2.302")
