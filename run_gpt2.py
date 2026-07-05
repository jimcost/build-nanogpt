import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

from train_gpt2 import GPT
from transformers import GPT2LMHeadModel

# determine run device
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

num_return_sequences = 5
max_length = 30

# Load model
source = "self"
if source != "hf":
    model = GPT.from_pretrained("gpt2")
else:
    model = GPT2LMHeadModel.from_pretrained("gpt2")

model.eval()
model.to(device)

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