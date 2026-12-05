
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bpe_tokenizer import BPETokenizer
from gpt_model import MiniGPT

# -----------------------------
# CONFIGURATION
# -----------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BLOCK_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 3000
LEARNING_RATE = 0.0003

EVAL_INTERVAL = 100
PATIENCE = 8

TOKENIZER_PATH = ROOT / "tokenizer_shakespeare.json"
DATA_PATH = ROOT / "data" / "shakespeare.txt"
CHECKPOINT_PATH = ROOT / "model" / "checkpoints" / "shakespeare_gpt.pt"

print("Mini GPT - Shakespeare Training")
print("Device:", DEVICE)

# -----------------------------
# LOAD TOKENIZER AND DATA
# -----------------------------

tokenizer = BPETokenizer.load(TOKENIZER_PATH)

text = DATA_PATH.read_text(encoding="utf-8")
token_ids = tokenizer.encode(text)

data = torch.tensor(token_ids, dtype=torch.long)

print("Vocabulary:", len(tokenizer.vocab))
print("Total tokens:", len(data))

if len(data) <= BLOCK_SIZE + 2:
    raise ValueError("Dataset is too small.")

# Train/validation split
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

# -----------------------------
# BATCH GENERATOR
# -----------------------------

def get_batch(source):
    positions = torch.randint(
        0,
        len(source) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        source[i:i + BLOCK_SIZE] for i in positions
    ])

    y = torch.stack([
        source[i + 1:i + BLOCK_SIZE + 1] for i in positions
    ])

    return x.to(DEVICE), y.to(DEVICE)

# -----------------------------
# CREATE MODEL
# -----------------------------

model = MiniGPT(
    vocab_size=len(tokenizer.vocab),
    embed_dim=128,
    num_heads=4,
    num_layers=2,
    block_size=BLOCK_SIZE
).to(DEVICE)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# -----------------------------
# EVALUATION
# -----------------------------

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}

    for name, source in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = []

        for _ in range(10):
            x, y = get_batch(source)
            _, loss = model(x, y)
            losses.append(loss.item())

        results[name] = sum(losses) / len(losses)

    model.train()
    return results

# -----------------------------
# TRAINING LOOP
# -----------------------------

best_val_loss = float("inf")
steps_without_improvement = 0

model.train()

for step in range(1, EPOCHS + 1):

    x, y = get_batch(train_data)

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    optimizer.step()

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss()

        print(
            f"Step {step}/{EPOCHS} | "
            f"Train: {losses['train']:.4f} | "
            f"Validation: {losses['val']:.4f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            steps_without_improvement = 0

            CHECKPOINT_PATH.parent.mkdir(
                parents=True, exist_ok=True
            )

            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": len(tokenizer.vocab),
                "block_size": BLOCK_SIZE,
                "embed_dim": 128,
                "num_heads": 4,
                "num_layers": 2,
            }, CHECKPOINT_PATH)

            print("Best checkpoint saved!")

        else:
            steps_without_improvement += 1

        if steps_without_improvement >= PATIENCE:
            print("Early stopping: validation loss stopped improving.")
            break

print("\nTraining finished.")
print("Best validation loss:", best_val_loss)
print("Checkpoint:", CHECKPOINT_PATH)
