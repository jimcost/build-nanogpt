import time
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

from train_gpt2 import GPT, GPTConfig
from transformers import GPT2LMHeadModel

class DataLoaderLite:

    def __init__(self, B, T):
        self.B = B
        self.T = T

        with open('./from_scratch/input.txt') as f:
            self.data = f.read()
        
        enc = tiktoken.get_encoding("gpt2")
        tokens = enc.encode(self.data)
        self.tokens = torch.tensor(tokens)

        # state
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position:self.current_position+B*T+1]
        x = (buf[:-1].view(B,T))
        y = (buf[1:].view(B,T))
        # advance the position of the current tensor
        self.current_position += B*T
        if self.current_position + B*T + 1 > len(self.tokens):
            self.current_position = 0
        return x, y

# determine run device
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

# Set seeds
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

# Set precision
torch.set_float32_matmul_precision("high")

num_return_sequences = 5
max_length = 30

# Load model
source = "self"
if source != "hf":
    model = GPT(GPTConfig)
else:
    model = GPT2LMHeadModel.from_pretrained("gpt2")

model.eval()
model.to(device)
model = torch.compile(model)

### DEVELOPMENT ###
# train_loader = DataLoaderLite(B=16, T=1024)
train_loader = DataLoaderLite(B=4, T=128)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
for i in range(50):
    t0 = time.time()
    x,y = train_loader.next_batch()
    x,y = x.to(device), y.to(device)
    optimizer.zero_grad()
    # with torch.autocast(device_type=device, dtype=torch.bfloat16):
    logits, loss = model(x,y)
    loss.backward()
    optimizer.step()
    # torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1-t0) * 1000
    tokens_per_second = (train_loader.B * train_loader.T) / (t1 - t0)
    print(f"Step {i}, loss: {loss.item()}, dt: {dt:.2f}ms, tok/s: {tokens_per_second:.2f}")

import sys; sys.exit(0)

# Prepare tokens
encoder = tiktoken.get_encoding("gpt2")
tokens  = encoder.encode("Hello, I am a language model,")
tokens = torch.tensor(tokens, dtype=torch.long)
tokens = tokens.squeeze(0).repeat(num_return_sequences, 1)
x = tokens.to(device) # (B, T, vocab_size)

# Generate code block by batch
torch.manual_seed(42)
torch.cuda.manual_seed(42)
while x.size(1) < max_length:
    # forward the model to get the logits
    with torch.no_grad():
        logits = model(x)
        if source == "hf":
            logits = logits[0]

        # take the logits from the last position
        logits = logits[:,-1,:] # (B, vocab_size)
        # obtain probabilities
        probs = F.softmax(logits, dim=-1) # (B, vocab_size)
        # obtain topk probabilities
        topk_probs, topk_inds = torch.topk(probs, 50, dim=-1)
        # select token from topk probabilities
        ix = torch.multinomial(topk_probs, 1) # (B, 1)
        # gather the corresponding indices
        xcol = torch.gather(topk_inds, -1, ix) # (B, 1)
        # append to the sequence
        x = torch.cat((x, xcol), dim=1) # (B, T + iteration)

# print the generated text
for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = encoder.decode(tokens)
    print(">", decoded)