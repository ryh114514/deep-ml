import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== N-gram 兜底 =====================

class NGramModel:
    def __init__(self, order=5, discount=0.75, alpha=0.1):
        self.order = max(1, order)
        self.D = discount
        self.alpha = alpha
        self.counts = [dict() for _ in range(self.order)]
        self.totals = [dict() for _ in range(self.order)]
        self.distinct = [dict() for _ in range(self.order)]
        self.vocab = set()
        self.unk = '<UNK>'
        self.uni_p = {}

    def train(self, text):
        self.vocab = set(text) | {self.unk}
        if not text:
            # 极短文本兜底
            for c in self.vocab:
                self.uni_p[c] = 1.0 / len(self.vocab)
            return
        counts, totals, distinct = self.counts, self.totals, self.distinct
        n = len(text)
        for i in range(n):
            c = text[i]
            for k in range(self.order):
                if i < k:
                    break
                h = text[i - k:i]
                d = counts[k].get(h)
                if d is None:
                    d = {}
                    counts[k][h] = d
                old = d.get(c, 0)
                d[c] = old + 1
                if old == 0:
                    distinct[k][h] = distinct[k].get(h, 0) + 1
                totals[k][h] = totals[k].get(h, 0) + 1

        V = max(1, len(self.vocab))
        d0 = counts[0].get('', {})
        tot0 = totals[0].get('', 0)
        denom = tot0 + self.alpha * V
        for c in self.vocab:
            self.uni_p[c] = max((d0.get(c, 0) + self.alpha) / denom, 1e-12)

    def logprob_char(self, prefix, ch):
        c = ch if ch in self.vocab else self.unk
        p = self.uni_p[c]
        for k in range(1, self.order):
            if len(prefix) < k:
                break
            h = prefix[-k:]
            d = self.counts[k].get(h)
            if d is None:
                continue
            cnt = d.get(c, 0)
            tot = self.totals[k][h]
            p = (max(cnt - self.D, 0) + self.D * self.distinct[k][h] * p) / tot
        return math.log(max(p, 1e-12))


# ===================== Transformer =====================

class CharTransformer(nn.Module):
    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=2,
                 block_size=128, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=n_embd, nhead=n_head, dim_feedforward=4 * n_embd,
                dropout=dropout, batch_first=True, norm_first=True,
            ) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)
        mask = torch.triu(
            torch.full((T, T), float('-inf'), device=idx.device, dtype=x.dtype),
            diagonal=1,
        )
        for block in self.blocks:
            x = block(x, src_mask=mask)
        x = self.ln_f(x)
        return self.head(x)


def build_vocab(text, min_freq=1):
    counter = {}
    for ch in text:
        counter[ch] = counter.get(ch, 0) + 1
    chars = sorted(ch for ch, c in counter.items() if c >= min_freq)
    stoi = {ch: i for i, ch in enumerate(chars)}
    stoi['<UNK>'] = len(stoi)
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def get_batch(data, block_size, batch_size, device):
    n = data.numel()
    hi = n - block_size - 1
    if hi <= 0:
        raise ValueError(f"data too short: n={n}, block_size={block_size}")
    ix = torch.randint(0, hi, (batch_size,))
    offs = torch.arange(block_size + 1)
    idx = ix.unsqueeze(1) + offs.unsqueeze(0)
    chunk = data[idx]
    return chunk[:, :-1].to(device), chunk[:, 1:].to(device)


def train_transformer(text, time_budget, device):
    n_embd, n_head, n_layer = 128, 4, 2
    n = len(text)
    # 太短直接跳过 transformer，交给 n-gram
    if n < 16:
        return None
    block_size = min(128, n - 2)
    if block_size < 4:
        return None

    batch_size = 32
    max_steps = 20000
    lr = 1e-3

    stoi, itos = build_vocab(text)
    data = torch.tensor([stoi.get(ch, stoi['<UNK>']) for ch in text],
                        dtype=torch.long)
    if data.numel() < block_size + 2:
        return None

    model = CharTransformer(
        vocab_size=len(stoi), n_embd=n_embd, n_head=n_head,
        n_layer=n_layer, block_size=block_size, dropout=0.0,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps)

    model.train()
    t0 = time.time()
    step = 0
    while step < max_steps:
        if time.time() - t0 > time_budget:
            break
        x, y = get_batch(data, block_size, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1

    model.eval()
    model.to('cpu')

    counts = torch.bincount(data, minlength=len(stoi)).float()
    alpha = 1e-3
    log_unigram = torch.log(
        (counts + alpha) / (counts.sum() + alpha * len(stoi))
    )

    return {
        'model': model,
        'stoi': stoi,
        'block_size': block_size,
        'log_unigram': log_unigram,
        'steps': step,
    }


@torch.no_grad()
def transformer_logprob(tf, seq):
    model = tf['model']
    stoi = tf['stoi']
    block_size = tf['block_size']
    log_unigram = tf['log_unigram']
    n = len(seq)
    if n == 0:
        return []
    unk = stoi['<UNK>']
    ids = [stoi.get(ch, unk) for ch in seq]
    logps = [0.0] * n
    logps[0] = min(float(log_unigram[ids[0]]), 0.0)
    if n == 1:
        return logps

    L = max(1, block_size // 2)
    ctx_len = block_size - L
    if ctx_len < 1:
        ctx_len = 1

    pos = 1
    while pos < n:
        end = min(pos + L, n)
        ctx_start = max(0, pos - ctx_len)
        x_ids = ids[ctx_start:end - 1]
        if not x_ids:
            logps[pos] = min(float(log_unigram[ids[pos]]), 0.0)
            pos += 1
            continue
        # 保证不超过 block_size（虽然上面推导已经保证了，这里再保险一下）
        if len(x_ids) > block_size:
            x_ids = x_ids[-block_size:]
        x = torch.tensor([x_ids], dtype=torch.long)
        logits = model(x)
        log_probs = F.log_softmax(logits[0], dim=-1)
        t_start = len(x_ids) - (end - pos)
        for k in range(end - pos):
            t = t_start + k
            logps[pos + k] = min(float(log_probs[t, ids[pos + k]]), 0.0)
        pos = end
    return logps


# ===================== 对外接口 =====================

def train(text: str):
    t_start = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n = len(text)

    # ---- 1) n-gram：order 自适应，短文本也能兜底 ----
    ng_order = min(5, max(1, n))
    ng = NGramModel(order=ng_order, discount=0.75, alpha=0.1)
    ng.train(text)

    # ---- 2) 划分验证段（太短就不验证，直接纯 n-gram）----
    if n < 32:
        return {'ng': ng, 'tf': None, 'w': 0.0, 'best_bpc': float('inf'),
                'ng_order': ng_order}

    val_size = min(4000, max(1, n // 10))
    train_text = text[:-val_size]
    val_text = text[-val_size:]

    # 用训练子集重新训 n-gram，避免验证泄漏
    ng = NGramModel(order=min(5, max(1, len(train_text))),
                    discount=0.75, alpha=0.1)
    ng.train(train_text)
    ng_order = ng.order

    # ---- 3) transformer，动态预算 ----
    remaining = 110.0 - (time.time() - t_start)
    tf_budget = max(5.0, remaining - 8.0)
    tf = train_transformer(train_text, tf_budget, device)

    if tf is None or len(val_text) < 2:
        return {'ng': ng, 'tf': None, 'w': 0.0, 'best_bpc': float('inf'),
                'ng_order': ng_order}

    # ---- 4) 验证段网格搜索混合权重 ----
    win = ng_order - 1
    lp_ng = [ng.logprob_char(val_text[max(0, i - win):i], val_text[i])
             for i in range(len(val_text))]
    lp_tf = transformer_logprob(tf, val_text)

    best_w, best_bpc = 0.0, float('inf')
    for w in [i / 10 for i in range(11)]:
        mixed = [w * a + (1 - w) * b for a, b in zip(lp_tf, lp_ng)]
        bpc = -sum(mixed) / len(mixed) / math.log(2)
        if bpc < best_bpc:
            best_bpc, best_w = bpc, w

    return {'ng': ng, 'tf': tf, 'w': best_w, 'best_bpc': best_bpc,
            'ng_order': ng_order}


def logprob(handle, seq: str):
    n = len(seq)
    if n == 0:
        return []

    ng = handle['ng']
    win = handle['ng_order'] - 1
    lp_ng = [ng.logprob_char(seq[max(0, i - win):i], seq[i]) for i in range(n)]

    tf = handle['tf']
    w = handle['w']

    # 没有 transformer、或验证选了纯 n-gram，直接返回
    if tf is None or w <= 0.0:
        return [min(v, 0.0) for v in lp_ng]

    lp_tf = transformer_logprob(tf, seq)
    out = [0.0] * n
    for i in range(n):
        out[i] = min(w * lp_tf[i] + (1.0 - w) * lp_ng[i], 0.0)
    return out