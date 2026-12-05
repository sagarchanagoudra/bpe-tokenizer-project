
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Causal Self Attention
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        sequence_length = x.shape[1]

        # Prevent the model from seeing future tokens.
        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        output, _ = self.attention(
            x, x, x,
            attn_mask=mask,
            need_weights=False
        )

        return self.dropout(output)


# 2. Feed Forward Network
class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


# 3. Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()

        self.attention = CausalSelfAttention(
            embed_dim, num_heads, dropout
        )

        self.feed_forward = FeedForward(embed_dim, dropout)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


# 4. Mini GPT Model
class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        block_size=128,
        dropout=0.1
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim
        )

        self.position_embedding = nn.Embedding(
            block_size, embed_dim
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embed_dim, num_heads, dropout
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(embed_dim)
        self.output_head = nn.Linear(embed_dim, vocab_size)

    # 5. Forward Pass
    def forward(self, input_ids, targets=None):
        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.block_size:
            raise ValueError("Input exceeds model block size")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss

    # 6. Advanced Text Generation
    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=None,
        top_p=None
    ):
        self.eval()

        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")

        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1")

        for _ in range(max_new_tokens):

            # Keep recent context
            context = input_ids[:, -self.block_size:]

            logits, _ = self(context)

            # Last token predictions
            logits = logits[:, -1, :]

            # Temperature sampling
            logits = logits / temperature

            # Top-K sampling
            if top_k is not None:
                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)

                threshold = values[:, [-1]]

                logits[logits < threshold] = float("-inf")

            # Top-P sampling
            if top_p is not None and top_p < 1.0:

                sorted_logits, sorted_indices = torch.sort(
                    logits,
                    descending=True
                )

                sorted_probs = F.softmax(
                    sorted_logits,
                    dim=-1
                )

                cumulative_probs = torch.cumsum(
                    sorted_probs,
                    dim=-1
                )

                remove = cumulative_probs > top_p

                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False

                indices_to_remove = torch.zeros_like(
                    logits,
                    dtype=torch.bool
                )

                indices_to_remove.scatter_(
                    1,
                    sorted_indices,
                    remove
                )

                logits[indices_to_remove] = float("-inf")

            # Calculate probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Select next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

        return input_ids
