"""Deep-network embedding datasets -> data/<name>.npz (X float32, y int64); bench.data.load() picks them up.

Text (LLM / sentence encoders, last-token or mean pooling, L2-normalised):
  llm_news20    20 Newsgroups (headers/footers/quotes removed), Qwen3-Embedding-0.6B (1024-d)
  st_news20     the same texts, all-MiniLM-L6-v2 (384-d): a small sentence encoder for contrast
  llm_agnews    AG News, 30k sample, Qwen3-Embedding-0.6B (4 topics)
  llmh_agnews   the same texts, raw LLM hidden states: Qwen2.5-0.5B last layer, mean-pooled (not an embedding model)
  llm_dbpedia   DBpedia-14, 30k sample, Qwen3-Embedding-0.6B (14 classes)
  llm_banking77 Banking77 (train + test), Qwen3-Embedding-0.6B (77 fine-grained intents)
  llm_emotion   dair-ai/emotion (train), Qwen3-Embedding-0.6B (6 emotions: weak cluster structure)
Images (vision networks, 224 px, GPU preprocessing):
  dino_cifar100 CIFAR-100 train (50k), DINOv2-small CLS token (384-d, 100 classes)
  clip_cifar10  CIFAR-10 train (50k), CLIP ViT-B/32 image embedding (512-d)

Needs transformers + datasets: a venv with system site packages at /work/.embedvenv (see runs/overnight.sh).
    ./run.sh /work/.embedvenv/bin/python bench/prep_embed.py [names...]
"""
import os
import sys

os.environ.setdefault('HF_HOME', '/work/.hf_cache')
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
DEV = 'cuda'


def save(name, X, y):
    X = np.asarray(X, np.float32); y = np.asarray(y, np.int64)
    assert np.isfinite(X).all() and len(X) == len(y)
    tmp = os.path.join(ROOT, f'.{name}.tmp.npz')
    np.savez(tmp, X=X, y=y)
    os.replace(tmp, os.path.join(ROOT, f'{name}.npz'))
    print(name, X.shape, 'classes', len(np.unique(y)), flush=True)


def sample(n, m, seed=0):
    return np.sort(np.random.default_rng(seed).permutation(n)[:m]) if n > m else np.arange(n)


# ---- text sources ----
def news20_texts():
    from sklearn.datasets import fetch_20newsgroups
    d = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'), data_home=os.path.join(ROOT, 'sklearn'))
    keep = [i for i, t in enumerate(d.data) if len(t.strip()) >= 20]
    return [d.data[i] for i in keep], d.target[keep]


def hf_texts(repo, split, text, label, m=None, config=None):
    """Read a Hugging Face dataset's parquet files directly (the datasets package needs NumPy 2 for its pyarrow)."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.endswith('.parquet')
             and os.path.basename(f).startswith(split) and (config is None or f.split('/')[0] == config)]
    if not files:
        raise FileNotFoundError(f'{repo} {config} {split}: no parquet files')
    df = pd.concat([pd.read_parquet(hf_hub_download(repo, f, repo_type='dataset')) for f in sorted(files)], ignore_index=True)
    idx = sample(len(df), m) if m else np.arange(len(df))
    df = df.iloc[idx]
    return [str(t) for t in df[text]], df[label].to_numpy()


# ---- text encoders ----
@torch.no_grad()
def encode(texts, model_id, pool, max_len=512, bs=32):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, padding_side='left' if pool == 'last' else 'right')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(DEV).eval()
    order = np.argsort([len(t) for t in texts])            # length-sorted batches: little padding
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    for s in range(0, len(texts), bs):
        ii = order[s:s + bs]
        b = tok([texts[i] for i in ii], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(DEV)
        h = model(**b).last_hidden_state.float()
        if pool == 'last':                                  # left padding: the last position is the final token
            e = h[:, -1]
        else:
            msk = b['attention_mask'][..., None].float()
            e = (h * msk).sum(1) / msk.sum(1).clamp_min(1)
        if pool != 'mean_raw':
            e = torch.nn.functional.normalize(e, dim=1)
        out[ii] = e.cpu().numpy()
    del model; torch.cuda.empty_cache()
    return out


QWEN = 'Qwen/Qwen3-Embedding-0.6B'
MINI = 'sentence-transformers/all-MiniLM-L6-v2'


def text_set(name):
    if name in ('llm_news20', 'st_news20'):
        T, y = news20_texts()
        return encode(T, QWEN, 'last') if name == 'llm_news20' else encode(T, MINI, 'mean', max_len=256), y
    if name in ('llm_agnews', 'llmh_agnews'):
        T, y = hf_texts('fancyzhx/ag_news', 'train', 'text', 'label', 30000)
        return (encode(T, QWEN, 'last') if name == 'llm_agnews' else encode(T, 'Qwen/Qwen2.5-0.5B', 'mean_raw')), y
    if name == 'llm_dbpedia':
        T, y = hf_texts('fancyzhx/dbpedia_14', 'train', 'content', 'label', 30000)
        return encode(T, QWEN, 'last'), y
    if name == 'llm_banking77':
        T1, y1 = hf_texts('mteb/banking77', 'train', 'text', 'label')
        T2, y2 = hf_texts('mteb/banking77', 'test', 'text', 'label')
        return encode(T1 + T2, QWEN, 'last'), np.concatenate([y1, y2])
    if name == 'llm_emotion':
        T, y = hf_texts('dair-ai/emotion', 'train', 'text', 'label', config='split')
        return encode(T, QWEN, 'last'), y
    raise KeyError(name)


# ---- images ----
@torch.no_grad()
def image_set(name):
    import torchvision
    raw = os.path.join(ROOT, 'raw')
    if name == 'dino_cifar100':
        ds = torchvision.datasets.CIFAR100(raw, train=True, download=True)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        from transformers import AutoModel
        model = AutoModel.from_pretrained('facebook/dinov2-small', torch_dtype=torch.float16).to(DEV).eval()
        f = lambda px: model(pixel_values=px).pooler_output
    elif name == 'clip_cifar10':
        ds = torchvision.datasets.CIFAR10(raw, train=True, download=True)
        mean, std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
        from transformers import CLIPModel
        model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32', torch_dtype=torch.float16).to(DEV).eval()
        f = lambda px: model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
    else:
        raise KeyError(name)
    imgs = torch.as_tensor(ds.data)                         # [n, 32, 32, 3] uint8
    y = np.asarray(ds.targets)
    m = torch.tensor(mean, device=DEV)[None, :, None, None]; s = torch.tensor(std, device=DEV)[None, :, None, None]
    out = []
    for i in range(0, len(imgs), 256):
        px = imgs[i:i + 256].to(DEV).permute(0, 3, 1, 2).float() / 255
        px = torch.nn.functional.interpolate(px, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
        out.append(f(((px - m) / s).half()).float().cpu())
    del model; torch.cuda.empty_cache()
    return torch.cat(out).numpy(), y


TEXT = ['llm_news20', 'st_news20', 'llm_agnews', 'llmh_agnews', 'llm_dbpedia', 'llm_banking77', 'llm_emotion']
IMAGE = ['dino_cifar100', 'clip_cifar10']

if __name__ == '__main__':
    names = sys.argv[1:] or TEXT + IMAGE
    for nm in names:
        if os.path.exists(os.path.join(ROOT, f'{nm}.npz')):
            print(nm, 'exists'); continue
        try:
            X, y = (image_set if nm in IMAGE else text_set)(nm)
            save(nm, X, y)
        except Exception as e:                              # one failed download must not stop the others
            print('FAILED', nm, repr(e)[:300], flush=True)
