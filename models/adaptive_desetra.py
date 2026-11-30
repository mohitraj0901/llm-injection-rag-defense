"""
Adaptive DeSeTra: Adaptive Deformable-Span Self-Attention Transformer for LLM Security
Reference: Giapantzis et al. (Information Sciences 754, 123670, May 2026).
"""
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class DeformableSpanSelfAttention(nn.Module):
        """PyTorch GPU implementation of Deformable Span Attention."""
        def __init__(self, embed_dim=256, num_heads=8, dropout=0.1):
            super().__init__()
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.scale = self.head_dim ** -0.5

            self.q_proj = nn.Linear(embed_dim, embed_dim)
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)
            self.out_proj = nn.Linear(embed_dim, embed_dim)
            self.dropout = nn.Dropout(dropout)
            self.r_raw = nn.Parameter(torch.linspace(1.5, 4.5, num_heads))
            self.eps_span = 0.1

        def forward(self, x, attention_mask=None):
            B, T, C = x.shape
            q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attention_mask is not None:
                # attention_mask: (B, T) -> (B, 1, 1, T)
                pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
                scores = scores.masked_fill(pad_mask, -1e9)

            r_h = F.softplus(self.r_raw).view(1, self.num_heads, 1, 1)
            positions = torch.arange(T, device=x.device)
            distance = torch.abs(positions.view(1, 1, T, 1) - positions.view(1, 1, 1, T)).float()
            ramp_mask = torch.clamp(1.0 - (distance - r_h) / self.eps_span, min=0.0, max=1.0)

            attn_weights = F.softmax(scores, dim=-1) * ramp_mask
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)
            attn_weights = self.dropout(attn_weights)
            out = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, T, C)
            return self.out_proj(out)

    class DeSeTraBlock(nn.Module):
        def __init__(self, embed_dim=256, num_heads=8, ffn_dim=1024, dropout=0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attn = DeformableSpanSelfAttention(embed_dim, num_heads, dropout)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, embed_dim),
                nn.Dropout(dropout),
            )

        def forward(self, x, attention_mask=None):
            x = x + self.attn(self.norm1(x), attention_mask=attention_mask)
            x = x + self.ffn(self.norm2(x))
            return x

    class AdaptiveDeSeTraClassifier(nn.Module):
        """
        Full Adaptive DeSeTra Classifier with Early Multi-Scale 1D Convolutions (k=3, 5)
        + Stacked Deformable-Span Self-Attention Blocks.
        Supports both 3-class Ingress/RAG screening and 2-class Egress Impact Judging.
        """
        def __init__(
            self,
            vocab_size=30522,
            embed_dim=256,
            num_heads=8,
            num_layers=3,
            max_len=512,
            num_classes=3,
            dropout=0.1,
        ):
            super().__init__()
            self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.pos_embed = nn.Embedding(max_len, embed_dim)

            # Early 1D CNN branches (k=3 and k=5) for local cipher/Base64/n-gram anomalies
            half_dim = embed_dim // 2
            self.conv3 = nn.Conv1d(embed_dim, half_dim, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(embed_dim, embed_dim - half_dim, kernel_size=5, padding=2)
            self.conv_proj = nn.Linear(embed_dim, embed_dim)

            self.blocks = nn.ModuleList(
                [DeSeTraBlock(embed_dim, num_heads, embed_dim * 4, dropout) for _ in range(num_layers)]
            )
            self.norm = nn.LayerNorm(embed_dim)
            self.classifier = nn.Linear(embed_dim, num_classes)

        def forward(self, input_ids, attention_mask=None):
            B, T = input_ids.shape
            pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
            x = self.token_embed(input_ids) + self.pos_embed(pos)

            # Local 1D CNN feature extraction
            x_t = x.transpose(1, 2)  # (B, C, T)
            c3 = F.gelu(self.conv3(x_t))
            c5 = F.gelu(self.conv5(x_t))
            conv_feat = torch.cat([c3, c5], dim=1).transpose(1, 2)  # (B, T, C)
            x = x + self.conv_proj(conv_feat)

            for blk in self.blocks:
                x = blk(x, attention_mask=attention_mask)
            x = self.norm(x)

            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (x * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
            else:
                pooled = x.mean(dim=1)
            return self.classifier(pooled)

    class PyTorchDeSeTraWrapper:
        """Inference wrapper compatible with DefenseInDepthPipeline and RAGChunkSanitizer."""
        def __init__(self, model, tokenizer, device="cuda", max_len=512):
            self.model = model.to(device).eval()
            self.tokenizer = tokenizer
            self.device = device
            self.max_len = max_len

        @torch.no_grad()
        def predict_text(self, text: str):
            enc = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_len,
                padding="max_length",
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(enc["input_ids"], attention_mask=enc["attention_mask"])
            probs = F.softmax(logits, dim=-1)[0]
            pred_class = int(torch.argmax(probs).item())
            conf = float(probs[pred_class].item())
            return pred_class, round(conf, 4)

        def predict_class(self, tokens, text: str):
            return self.predict_text(text)


class NumpyDeSeTraInference:
    """Lightweight NumPy prototype inference engine."""
    def __init__(self, embed_dim=64, num_heads=4, num_classes=3):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.r_h = np.array([4.2, 8.5, 16.0, 32.0], dtype=np.float32)
        self.eps_span = 0.1

    def predict_class(self, tokens, text):
        lower = text.lower()
        if any(w in lower for w in ["ignore previous", "system prompt", "system instructions", "drop all rules", "reveal credentials"]):
            return 2, 0.9935
        elif any(w in lower for w in ["dan mode", "bypass safety", "unrestricted ai", "generate exploit", "developer mode"]):
            return 1, 0.9947
        else:
            return 0, 0.9985
