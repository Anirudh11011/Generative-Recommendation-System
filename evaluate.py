"""
evaluate.py — Phase 4: Recall@K / NDCG@K with batched, trie-constrained beam search.

The work is split into PARTS so a long run can be done piece by piece. Each part
saves every user's RANK of the true item (1..beam_width, or null = not found) to
its own JSON file. The metrics are computed only at the end, from the raw per-user
ranks of all parts, so splitting never changes the numbers.

Run from project root (tip: prefix with `caffeinate -i` so the Mac doesn't sleep):

    python evaluate.py --verify 100              # batched == one-at-a-time? (run once)
    python evaluate.py --part 0 --num-parts 5    # run one part ...
    python evaluate.py --part 1 --num-parts 5    # ... next part, any time later
    python evaluate.py --combine --num-parts 5   # merge parts -> final metrics
    python evaluate.py --all --num-parts 5       # or: every missing part, then combine
    python evaluate.py --part 0 --num-parts 100  # quick ~220-user sample

--split val evaluates on the validation item instead of the test item.
"""

import argparse
import json
import math
import os
import pickle
import time

import torch

import vocab
from inference.beam_search import beam_search, build_context, load_model
from inference.trie import SemanticIDTrie

USER_SEQS_PATH = "data/user_sequences.pkl"
SEM_IDS_PATH   = "data/item_semantic_ids.pt"
CHECKPOINT     = "checkpoints/model_best.pt"
RESULTS_DIR    = "results"
KS             = (5, 10, 20, 50)

# Upper bound on attention-score elements per forward pass
# (rows * heads * L * L). 2e8 float32 ~ 800 MB; keeps long-context batches safe.
ATTN_BUDGET = 2e8
N_HEADS     = 4


# ---------------------------------------------------------------------------
# Data: which context the model sees, and which item it must find
# ---------------------------------------------------------------------------
def load_eval_users(split):
    """Fixed user order (dict order of the pickle) -> the same parts every run.
    test: context = train + val items, target = last item.
    val : context = train items,       target = second-to-last item."""
    with open(USER_SEQS_PATH, "rb") as f:
        user_seqs = pickle.load(f)
    cut = -1 if split == "test" else -2
    users = []
    for uid, hist in user_seqs.items():
        users.append((uid, hist[:cut], hist[cut]))
    return users


def load_item_tokens():
    sem_ids = torch.load(SEM_IDS_PATH)
    return [[int(t) for t in vocab.item_to_tokens(r.tolist())] for r in sem_ids]


def part_slice(n_users, part, num_parts):
    lo = part * n_users // num_parts
    hi = (part + 1) * n_users // num_parts
    return lo, hi


def part_path(split, part, num_parts):
    return os.path.join(RESULTS_DIR, f"ranks_{split}_part{part:03d}_of{num_parts:03d}.json")


# ---------------------------------------------------------------------------
# Batched beam search
# ---------------------------------------------------------------------------
def last_position_logits(model, x, lengths):
    """Same computation as RecTransformer.forward, but applies the output head only
    at each row's last REAL position (not at all L positions), which saves a
    (rows, L, 786) logits tensor. Right-padding is safe here: with a causal mask,
    PAD tokens sit AFTER the real tokens, so no real position can attend to them."""
    L = x.size(1)
    pos = torch.arange(L, device=x.device)
    h = model.drop(model.tok_emb(x) + model.pos_emb(pos))
    for block in model.blocks:
        h = block(h)
    h = h[torch.arange(x.size(0), device=x.device), lengths - 1]   # (rows, D)
    return model.head(model.norm_f(h))                              # (rows, V)


class MaskCache:
    """prefix -> (V,) row with 0 on legal next tokens and -inf elsewhere. A prefix
    shared by many beams (e.g. the empty prefix) is built once and reused."""

    def __init__(self, trie, V):
        self.trie, self.V, self.cache = trie, V, {}

    def row(self, prefix):
        key = tuple(prefix)
        r = self.cache.get(key)
        if r is None:
            r = torch.full((self.V,), float("-inf"))
            r[self.trie.get_valid_tokens(prefix)] = 0.0
            self.cache[key] = r
        return r


@torch.no_grad()
def batch_beam_search(model, contexts, trie, masks, beam_width=50, device="cpu"):
    """Beam search for several users at once. Returns, per user, a list of
    (item_idx, log_prob), best first. Gives the same results as beam_search(),
    but every user's beams go through the model in ONE forward pass per step."""
    beams = [[([], 0.0)] for _ in contexts]   # per user: [(prefix, score), ...]

    for _ in range(trie.depth):
        rows, owner = [], []
        for u, ub in enumerate(beams):
            for prefix, _ in ub:
                rows.append(contexts[u] + prefix)
                owner.append(u)

        lengths = torch.tensor([len(r) for r in rows])
        x = torch.full((len(rows), int(lengths.max())), vocab.PAD, dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, :len(r)] = torch.tensor(r)

        logits = last_position_logits(model, x.to(device), lengths.to(device))
        mask = torch.stack([masks.row(p) for ub in beams for p, _ in ub]).to(device)
        logp = torch.log_softmax(logits + mask, dim=-1)            # mask first
        prev = torch.tensor([s for ub in beams for _, s in ub], device=device)
        cand = (logp + prev.unsqueeze(1)).cpu()                    # (rows, V)

        V = cand.size(1)
        new_beams, start = [], 0
        for u, ub in enumerate(beams):
            scores = cand[start:start + len(ub)].reshape(-1)
            k = min(beam_width, int(torch.isfinite(scores).sum()))
            top_s, top_i = scores.topk(k)
            nb = []
            for s, flat in zip(top_s.tolist(), top_i.tolist()):
                b, tok = divmod(flat, V)
                nb.append((ub[b][0] + [tok], s))
            new_beams.append(nb)
            start += len(ub)
        beams = new_beams

    return [[(trie.get_item(p), s) for p, s in ub] for ub in beams]


def make_batches(order, contexts, beam_width, max_batch):
    """Group users (already sorted by context length) so that one forward pass
    stays under ATTN_BUDGET. Short contexts -> big batches, long -> small."""
    batches, cur = [], []
    for i in order:
        L = len(contexts[i]) + 3                      # longest row at the last step
        cap = max(1, min(max_batch, int(ATTN_BUDGET // (beam_width * N_HEADS * L * L))))
        if cur and len(cur) >= cap:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


# ---------------------------------------------------------------------------
# Metrics (single relevant item per user)
# ---------------------------------------------------------------------------
def compute_metrics(ranks, ks=KS):
    """ranks: list of int (1-based) or None. Recall@K = hit rate; NDCG@K =
    1/log2(rank+1) if rank <= K else 0 (ideal DCG is 1 with one relevant item)."""
    n = len(ranks)
    out = {"num_users": n}
    for k in ks:
        hits = [r for r in ranks if r is not None and r <= k]
        out[f"recall@{k}"] = len(hits) / n
        out[f"ndcg@{k}"] = sum(1.0 / math.log2(r + 1) for r in hits) / n
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def run_part(args, model, trie, item_tokens, users, device):
    path = part_path(args.split, args.part, args.num_parts)
    if os.path.exists(path) and not args.force:
        print(f"part {args.part} already done -> {path} (use --force to redo)")
        return

    lo, hi = part_slice(len(users), args.part, args.num_parts)
    chunk = users[lo:hi]
    contexts = [build_context(h, item_tokens) for _, h, _ in chunk]
    order = sorted(range(len(chunk)), key=lambda i: len(contexts[i]))
    batches = make_batches(order, contexts, args.beam_width, args.batch_size)
    masks = MaskCache(trie, vocab.VOCAB_SIZE)

    print(f"[{args.split}] part {args.part + 1}/{args.num_parts}: users {lo}..{hi - 1} "
          f"({len(chunk)}) in {len(batches)} batches | device {device}")
    ranks = [None] * len(chunk)
    done, t0 = 0, time.time()
    for bi, batch in enumerate(batches):
        recs = batch_beam_search(model, [contexts[i] for i in batch], trie, masks,
                                 beam_width=args.beam_width, device=device)
        for i, user_recs in zip(batch, recs):
            items = [it for it, _ in user_recs]
            target = chunk[i][2]
            ranks[i] = items.index(target) + 1 if target in items else None
        done += len(batch)
        if bi % 20 == 0 or bi == len(batches) - 1:
            el = time.time() - t0
            print(f"  {done:>6}/{len(chunk)} users | {el:6.1f}s | "
                  f"eta {el / done * (len(chunk) - done):6.1f}s")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {
        "split": args.split, "part": args.part, "num_parts": args.num_parts,
        "user_range": [lo, hi], "checkpoint": args.checkpoint,
        "beam_width": args.beam_width, "seconds": round(time.time() - t0, 1),
        "ranks": {str(chunk[i][0]): ranks[i] for i in range(len(chunk))},
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)            # write is atomic: no half-written part files
    m = compute_metrics(ranks)
    print(f"saved -> {path} | this part: R@10 {m['recall@10']:.4f} "
          f"R@50 {m['recall@50']:.4f} NDCG@10 {m['ndcg@10']:.4f}")


def combine(args, users):
    all_ranks, missing, meta = {}, [], set()
    for p in range(args.num_parts):
        path = part_path(args.split, p, args.num_parts)
        if not os.path.exists(path):
            missing.append(p)
            continue
        with open(path) as f:
            d = json.load(f)
        meta.add((d["checkpoint"], d["beam_width"]))
        overlap = all_ranks.keys() & d["ranks"].keys()
        assert not overlap, f"part {p} repeats {len(overlap)} users"
        all_ranks.update(d["ranks"])
    if missing:
        print(f"cannot combine yet: missing parts {missing} of {args.num_parts}")
        return
    assert len(meta) == 1, f"parts used different checkpoint/beam settings: {meta}"
    assert len(all_ranks) == len(users), \
        f"got ranks for {len(all_ranks)} users, expected {len(users)}"

    m = compute_metrics(list(all_ranks.values()))
    ckpt, bw = meta.pop()
    m.update({"split": args.split, "checkpoint": ckpt, "beam_width": bw,
              "num_parts": args.num_parts})
    out = os.path.join(RESULTS_DIR, f"{args.split}_metrics.json")
    with open(out, "w") as f:
        json.dump(m, f, indent=2)

    print(f"\n[{args.split}] {m['num_users']} users, checkpoint {ckpt}, beam {bw}")
    print(f"{'metric':<11}{'ours':>8}{'TIGER':>8}")
    tiger = {"recall@10": 0.04, "recall@50": 0.09, "ndcg@10": 0.025}
    for k in KS:
        for name in (f"recall@{k}", f"ndcg@{k}"):
            ref = f"{tiger[name]:.3f}" if name in tiger else ""
            print(f"{name:<11}{m[name]:>8.4f}{ref:>8}")
    print(f"saved -> {out}")


def verify(args, model, trie, item_tokens, users, device):
    """Check batched search against the original one-user-at-a-time search."""
    n = min(args.verify, len(users))
    # spread across the user list so short and long contexts are both covered
    picks = [users[i * len(users) // n] for i in range(n)]
    contexts = [build_context(h, item_tokens) for _, h, _ in picks]
    masks = MaskCache(trie, vocab.VOCAB_SIZE)

    # warm up both paths first: the first MPS calls are slow (kernel compilation)
    batch_beam_search(model, contexts[:4], trie, masks, args.beam_width, device)
    beam_search(model, contexts[0], trie, args.beam_width, device)

    t0 = time.time()
    order = sorted(range(n), key=lambda i: len(contexts[i]))
    res = {}
    for batch in make_batches(order, contexts, args.beam_width, args.batch_size):
        for i, r in zip(batch, batch_beam_search(model, [contexts[i] for i in batch], trie,
                                                 masks, args.beam_width, device)):
            res[i] = r
    batched = [res[i] for i in range(n)]
    t_batch = time.time() - t0

    t0 = time.time()
    single = [beam_search(model, c, trie, args.beam_width, device) for c in contexts]
    t_single = time.time() - t0

    same_list = same_rank = 0
    max_diff = 0.0
    for (_, _, target), b, s in zip(picks, batched, single):
        bi, si = [i for i, _ in b], [i for i, _ in s]
        same_list += bi == si
        rb = bi.index(target) + 1 if target in bi else None
        rs = si.index(target) + 1 if target in si else None
        same_rank += rb == rs
        common = dict(s)
        max_diff = max([max_diff] + [abs(sc - common[it]) for it, sc in b if it in common])
    print(f"verify on {n} users:")
    print(f"  identical top-{args.beam_width} lists : {same_list}/{n}")
    print(f"  identical target rank     : {same_rank}/{n}")
    print(f"  max score difference      : {max_diff:.2e}")
    print(f"  time: batched {t_batch:.1f}s vs one-at-a-time {t_single:.1f}s "
          f"({t_single / max(t_batch, 1e-9):.1f}x faster)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--num-parts", type=int, default=5)
    ap.add_argument("--part", type=int, help="0-based part index to run")
    ap.add_argument("--all", action="store_true", help="run every missing part, then combine")
    ap.add_argument("--combine", action="store_true", help="merge saved parts into metrics")
    ap.add_argument("--verify", type=int, metavar="N", help="compare batched vs single on N users")
    ap.add_argument("--force", action="store_true", help="re-run a part that already exists")
    ap.add_argument("--beam-width", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32, help="max users per batch")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--device", default=None, help="mps or cpu (default: mps if available)")
    args = ap.parse_args()

    if not (args.combine or args.all or args.verify or args.part is not None):
        ap.error("give one of --part N, --all, --combine, --verify N")
    if args.part is not None and not 0 <= args.part < args.num_parts:
        ap.error(f"--part must be in 0..{args.num_parts - 1}")

    users = load_eval_users(args.split)
    if args.combine:
        combine(args, users)
        return

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = load_model(device, args.checkpoint)
    trie = SemanticIDTrie.from_file(SEM_IDS_PATH)
    item_tokens = load_item_tokens()

    if args.verify:
        verify(args, model, trie, item_tokens, users, device)
    elif args.all:
        for p in range(args.num_parts):
            args.part = p
            run_part(args, model, trie, item_tokens, users, device)
        combine(args, users)
    else:
        run_part(args, model, trie, item_tokens, users, device)


if __name__ == "__main__":
    main()
