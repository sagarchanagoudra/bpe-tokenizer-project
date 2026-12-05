
from pathlib import Path
import sys
import argparse
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bpe_tokenizer import BPETokenizer
from gpt_model import MiniGPT


def main():
    parser = argparse.ArgumentParser(
        description="Generate text using your Mini GPT model"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="The future of technology"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=50
    )

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load tokenizer.
    tokenizer = BPETokenizer.load(
        ROOT / "tokenizer_v3.json"
    )

    # Load trained checkpoint.
    checkpoint_path = (
        ROOT / "model" / "checkpoints" / "minigpt.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train.py first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Rebuild the model using saved configuration.
    model = MiniGPT(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        block_size=checkpoint["block_size"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Convert prompt into token IDs.
    prompt_ids = tokenizer.encode(args.prompt)

    if not prompt_ids:
        raise ValueError("Prompt must produce at least one token.")

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    # Generate new tokens.
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.tokens
        )

    # Convert generated IDs back into text.
    generated_text = tokenizer.decode(
        output_ids[0].tolist()
    )

    print("\n========== MINI GPT OUTPUT ==========\n")
    print(generated_text)
    print("\n=====================================")


if __name__ == "__main__":
    main()
