
import torch
from gpt_model import MiniGPT


# Our current tokenizer has 479 vocabulary entries.
vocab_size = 479

model = MiniGPT(
    vocab_size=vocab_size,
    embed_dim=128,
    num_heads=4,
    num_layers=2,
    block_size=128
)

# Create a sample batch of token IDs.
input_ids = torch.randint(0, vocab_size, (2, 32))
targets = torch.randint(0, vocab_size, (2, 32))

logits, loss = model(input_ids, targets)

print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)
print("Training loss:", loss.item())

generated = model.generate(input_ids[:1, :5], max_new_tokens=10)

print("Generated token IDs:", generated.tolist())

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))
