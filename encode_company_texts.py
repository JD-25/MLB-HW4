"""Encode deduplicated pre-cutoff SEC business prose with pinned local HF BERT models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

PINNED_MODELS = {
    "bge_base": {
        "repo": "BAAI/bge-base-en-v1.5",
        "rev": "70e8c52057794ed37381f7da00a03097927500a7",
        "pooling": "cls",
        "prefix": "",
    },
    "gte_base": {
        "repo": "thenlper/gte-base",
        "rev": "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668",
        "pooling": "mean",
        "prefix": "",
    },
    "e5_large": {
        "repo": "intfloat/e5-large-v2",
        "rev": "b322e09026e4ea05f42beadf4d661fb4e101d311",
        "pooling": "mean",
        "prefix": "passage: ",
    },
}


class BertEncoderLocal(nn.Module):
    """Pure-PyTorch BERT encoder using fused scaled dot-product attention."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        h = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.d_head = h // self.n_heads
        eps = cfg["layer_norm_eps"]
        self.word_emb = nn.Embedding(cfg["vocab_size"], h)
        self.pos_emb = nn.Embedding(cfg["max_position_embeddings"], h)
        self.type_emb = nn.Embedding(cfg["type_vocab_size"], h)
        self.emb_ln = nn.LayerNorm(h, eps=eps)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q": nn.Linear(h, h),
                        "k": nn.Linear(h, h),
                        "v": nn.Linear(h, h),
                        "ao": nn.Linear(h, h),
                        "aln": nn.LayerNorm(h, eps=eps),
                        "ff1": nn.Linear(h, cfg["intermediate_size"]),
                        "ff2": nn.Linear(cfg["intermediate_size"], h),
                        "oln": nn.LayerNorm(h, eps=eps),
                    }
                )
                for _ in range(cfg["num_hidden_layers"])
            ]
        )

    def forward(self, input_ids: torch.Tensor, token_type_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.emb_ln(self.word_emb(input_ids) + self.pos_emb(pos_ids) + self.type_emb(token_type_ids))
        attn_mask = attention_mask[:, None, None, :].bool()
        for layer in self.layers:
            bsz, slen, hdim = x.shape
            q = layer["q"](x).view(bsz, slen, self.n_heads, self.d_head).transpose(1, 2)
            k = layer["k"](x).view(bsz, slen, self.n_heads, self.d_head).transpose(1, 2)
            v = layer["v"](x).view(bsz, slen, self.n_heads, self.d_head).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            ctx = ctx.transpose(1, 2).contiguous().view(bsz, slen, hdim)
            x = layer["aln"](x + layer["ao"](ctx))
            x = layer["oln"](x + layer["ff2"](F.gelu(layer["ff1"](x))))
        return x


def load_bert_weights(model: BertEncoderLocal, state: dict[str, torch.Tensor]) -> None:
    prefix = "bert." if "bert.embeddings.word_embeddings.weight" in state else ""
    mapping = {
        "word_emb.weight": f"{prefix}embeddings.word_embeddings.weight",
        "pos_emb.weight": f"{prefix}embeddings.position_embeddings.weight",
        "type_emb.weight": f"{prefix}embeddings.token_type_embeddings.weight",
        "emb_ln.weight": f"{prefix}embeddings.LayerNorm.weight",
        "emb_ln.bias": f"{prefix}embeddings.LayerNorm.bias",
    }
    for i in range(len(model.layers)):
        p = f"{prefix}encoder.layer.{i}."
        mapping.update(
            {
                f"layers.{i}.q.weight": f"{p}attention.self.query.weight",
                f"layers.{i}.q.bias": f"{p}attention.self.query.bias",
                f"layers.{i}.k.weight": f"{p}attention.self.key.weight",
                f"layers.{i}.k.bias": f"{p}attention.self.key.bias",
                f"layers.{i}.v.weight": f"{p}attention.self.value.weight",
                f"layers.{i}.v.bias": f"{p}attention.self.value.bias",
                f"layers.{i}.ao.weight": f"{p}attention.output.dense.weight",
                f"layers.{i}.ao.bias": f"{p}attention.output.dense.bias",
                f"layers.{i}.aln.weight": f"{p}attention.output.LayerNorm.weight",
                f"layers.{i}.aln.bias": f"{p}attention.output.LayerNorm.bias",
                f"layers.{i}.ff1.weight": f"{p}intermediate.dense.weight",
                f"layers.{i}.ff1.bias": f"{p}intermediate.dense.bias",
                f"layers.{i}.ff2.weight": f"{p}output.dense.weight",
                f"layers.{i}.ff2.bias": f"{p}output.dense.bias",
                f"layers.{i}.oln.weight": f"{p}output.LayerNorm.weight",
                f"layers.{i}.oln.bias": f"{p}output.LayerNorm.bias",
            }
        )
    model.load_state_dict({k: state[v] for k, v in mapping.items()}, strict=True)


def chunk_words(text: str, prefix: str, chunk_len: int = 175, stride: int = 150, max_chunks: int = 3) -> list[str]:
    words = text.split()
    if not words:
        return [prefix.strip()]
    chunks = []
    pos = 0
    while pos < len(words) and len(chunks) < max_chunks:
        piece = " ".join(words[pos : pos + chunk_len])
        chunks.append(f"{prefix}{piece}")
        if pos + chunk_len >= len(words):
            break
        pos += stride
    return chunks


def encode_model(model_key: str, docs: pd.DataFrame) -> np.ndarray:
    docs = docs.copy()
    docs["text_hash"] = [hashlib.sha1(t.encode("utf-8")).hexdigest()[:16] for t in docs["business_text"]]
    cache_p = Path(f"cache/emb_{model_key}.parquet")
    cached_map: dict[tuple[str, str, str], np.ndarray] = {}
    if cache_p.exists():
        cached = pd.read_parquet(cache_p)
        if "text_hash" in cached.columns:
            for _, r in cached.iterrows():
                cached_map[(r["sec_cik"], r["accessionNumber"], r["text_hash"])] = np.asarray(r[f"emb_{model_key}"], dtype=np.float32)

    need_mask = [
        (r["sec_cik"], r["accessionNumber"], r["text_hash"]) not in cached_map
        for _, r in docs.iterrows()
    ]
    todo_docs = docs[need_mask].reset_index(drop=True)
    if todo_docs.empty:
        print(f"[{model_key}] All {len(docs)} document embeddings loaded from {cache_p}", flush=True)
        return np.vstack([cached_map[(r["sec_cik"], r["accessionNumber"], r["text_hash"])] for _, r in docs.iterrows()])

    spec = PINNED_MODELS[model_key]
    repo, rev = spec["repo"], spec["rev"]
    cfg = json.load(open(hf_hub_download(repo, "config.json", revision=rev), encoding="utf-8"))
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=rev))
    wt = load_file(hf_hub_download(repo, "model.safetensors", revision=rev))

    model = BertEncoderLocal(cfg).eval()
    load_bert_weights(model, wt)
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=cfg.get("pad_token_id", 0), pad_token="[PAD]")

    all_chunks = []
    doc_slices = []
    for text in todo_docs["business_text"].tolist():
        c = chunk_words(text, spec["prefix"])
        doc_slices.append((len(all_chunks), len(all_chunks) + len(c)))
        all_chunks.extend(c)

    print(f"[{model_key}] Encoding {len(all_chunks)} chunks across {len(todo_docs)} updated documents...", flush=True)
    chunk_embs = []
    batch_sz = 32
    with torch.no_grad():
        for i in range(0, len(all_chunks), batch_sz):
            batch = tok.encode_batch(all_chunks[i : i + batch_sz])
            ids = torch.tensor([b.ids for b in batch], dtype=torch.long)
            tids = torch.tensor([b.type_ids for b in batch], dtype=torch.long)
            mask = torch.tensor([b.attention_mask for b in batch], dtype=torch.long)
            out = model(ids, tids, mask)
            if spec["pooling"] == "cls":
                emb = out[:, 0, :]
            else:
                m = mask.unsqueeze(-1).float()
                emb = (out * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
            emb = F.normalize(emb, p=2, dim=-1)
            chunk_embs.append(emb.cpu().numpy().astype(np.float32))
            if (i // batch_sz + 1) % 5 == 0 or (i + batch_sz) >= len(all_chunks):
                print(f"[{model_key}] Batch {i // batch_sz + 1}/{(len(all_chunks) + batch_sz - 1) // batch_sz}", flush=True)

    full_chunks = np.vstack(chunk_embs)
    for idx, (s, e) in enumerate(doc_slices):
        sub = full_chunks[s:e]
        w = np.ones(len(sub), dtype=np.float32)
        w[0] = 1.5
        avg = (sub * w[:, None]).sum(axis=0)
        vec = avg / max(np.linalg.norm(avg), 1e-12)
        row = todo_docs.iloc[idx]
        cached_map[(row["sec_cik"], row["accessionNumber"], row["text_hash"])] = vec

    doc_embs = np.vstack([cached_map[(r["sec_cik"], r["accessionNumber"], r["text_hash"])] for _, r in docs.iterrows()])
    df_save = pd.DataFrame(
        {
            "sec_cik": docs["sec_cik"],
            "accessionNumber": docs["accessionNumber"],
            "text_hash": docs["text_hash"],
            f"emb_{model_key}": [doc_embs[i].tolist() for i in range(len(docs))],
        }
    )
    df_save.to_parquet(cache_p, index=False, compression="zstd")
    return doc_embs


def run_nn_qa(docs: pd.DataFrame, prod_df: pd.DataFrame, emb_mat: np.ndarray, model_key: str) -> None:
    """Nearest-neighbor QA gate across 15 diverse stocks."""
    comp = pd.read_csv("data/companies.csv", dtype=str)
    doc_idx = {(r["sec_cik"], r["accessionNumber"]): i for i, r in docs.iterrows()}
    prod = prod_df.merge(comp[["stock_id", "ticker", "company_name"]], on="stock_id", how="left")
    prod_vecs = np.vstack([emb_mat[doc_idx[(r["sec_cik"], r["accessionNumber"])]] for _, r in prod.iterrows()])

    warm_mask = prod["status"].isin(["established", "ipo_2025H2"]).to_numpy()
    warm_idx = np.where(warm_mask)[0]
    warm_vecs = prod_vecs[warm_idx]

    probe_sids = [
        "S001", "S010", "S014", "S033", "S068", "S110",
        "S154", "S155", "S160", "S177", "S179", "S188", "S192", "S193", "S197",
    ]
    print(f"\n=== Nearest-Neighbor QA ({model_key}) ===", flush=True)
    for sid in probe_sids:
        row_pos = prod.index[prod["stock_id"] == sid][0]
        sims = warm_vecs @ prod_vecs[row_pos]
        order = np.argsort(-sims)
        top_peers = []
        for k in order:
            wpos = warm_idx[k]
            if wpos == row_pos:
                continue
            r = prod.iloc[wpos]
            top_peers.append(f"{r['ticker'] or r['stock_id']}({r['hdr_sic']},{sims[k]:.3f})")
            if len(top_peers) == 5:
                break
        target = prod.iloc[row_pos]
        print(f"  {sid} {target['company_name'][:26]:26s} [{target['hdr_sic']}] -> {', '.join(top_peers)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["bge_base", "gte_base"])
    args = parser.parse_args()

    parsed = pd.read_parquet("cache/parsed_company_docs.parquet")
    unique_docs = parsed[["sec_cik", "accessionNumber", "business_text"]].drop_duplicates().reset_index(drop=True)
    prod_df = parsed[parsed["snapshot"] == "prod"].sort_values("stock_id").reset_index(drop=True)

    merged = unique_docs[["sec_cik", "accessionNumber"]].copy()
    for mkey in args.models:
        embs = encode_model(mkey, unique_docs)
        merged[f"emb_{mkey}"] = [embs[i].tolist() for i in range(len(unique_docs))]
        run_nn_qa(unique_docs, prod_df, embs, mkey)

    # Also merge any previously encoded models in cache
    for mkey in PINNED_MODELS:
        col = f"emb_{mkey}"
        cp = Path(f"cache/emb_{mkey}.parquet")
        if col not in merged.columns and cp.exists():
            sub = pd.read_parquet(cp)
            merged = merged.merge(sub, on=["sec_cik", "accessionNumber"], how="left")

    merged.to_parquet("cache/doc_embeddings.parquet", index=False, compression="zstd")
    print("\nSaved cache/doc_embeddings.parquet", flush=True)


if __name__ == "__main__":
    main()
