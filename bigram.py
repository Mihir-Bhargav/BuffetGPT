import torch 
import torch.nn as nn 
from torch.nn import functional as F

batch_size = 32 
block_size = 8 
max_iters = 3000
eval_interval = 300 
learning_rate = 1e-3 
eval_iters = 200 
torch.manual_seed(42) 
device = "cuda" if torch.cuda.is_available() else "cpu"

with open("input.txt", "r", encoding="utf-8") as f: 
    text = f.read()

replacements = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "―": "-",
    "…": "...", "⁄": "/", "∗": "*", "⎯": "-",
}
for old, new in replacements.items():
    text = text.replace(old, new)

# Drop private-use glyphs, replacement char (\ufffd), and stray PDF bullets/symbols
junk = set("\ue83a\uf0f0\ufffd●•›«·®")
text = "".join(ch for ch in text if ch not in junk)

chars = sorted(list(set(text)))
vocab_size = len(chars) 

stoi = {ch: i for i, ch in enumerate(chars)} 
itos = { ch:i for i,ch in enumerate(chars)} 
encode = lambda s: [stoi[c] for c in s] 
decode = lambda l:[itos[i] for i in l] 

#split data 
data = torch.tensor(encode(text), dtype=torch.long) # essentially, we are saying that make the integers which represent the text into tensors 
n = int(0.9*len(data)) 
train_data = data[:n] 
val_data = data[n:] 

def get_batch(split): 
    data = train_data if split == "train" else "val_data" 
    ix = torch.randint(len(data)-block_size, (batch_size, ))
    x = torch.stack([data][i:i+block_size] for i in ix) 
    y = torch.stack([data][i + 1: i+block_size+1] for i in ix)
    x = x.to(device=device)
    y = y.to(device=device) 
    return x, y 





