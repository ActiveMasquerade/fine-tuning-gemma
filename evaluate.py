"""Corrected CaseHOLD evaluation for base vs. LoRA-fine-tuned Gemma 3 1B IT.

Fixes relative to the eval cells in fine_tune.py:
  1. Off-by-one: logits at position t predict token t+1, so the answer letter is
     scored from the logits at the LAST PROMPT token, not at the answer token.
  2. Candidate tokens: training supervised " A".." E" (leading space, ids 562..),
     but the old eval scored "A".."E" (no space, different ids).
  3. Fair baseline: the instruct base model is also scored with its native chat
     template, not only the raw training prompt it never saw.
  4. Full 3,600-example test split, with 95% CIs and a paired McNemar test
     instead of a bare point estimate.
"""
import argparse, json, math, os, time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D", "E"]


def engineer_prompt(ex):  # identical to the training prompt in fine_tune.py
    return f"""Answer the legal reasoning question given below with correct option, answer with exactly only one letter:
  A,B,C,D,E [this is for a law exam in the USA] {ex["context"]}
  A:{ex["endings"][0]}
  B:{ex["endings"][1]}
  C:{ex["endings"][2]}
  D:{ex["endings"][3]}
  E:{ex["endings"][4]}
  Answer:"""


def build_inputs(tok, ds, fmt):
    out = []
    for ex in ds:
        p = engineer_prompt(ex)
        if fmt == "raw":  # exactly what the model saw during training (BOS + prompt)
            ids = tok(p)["input_ids"]
        else:  # native chat format for the instruct model
            ids = tok.apply_chat_template([{"role": "user", "content": p}],
                                          add_generation_prompt=True, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
        out.append(ids)
    return out


def letter_ids(tok, fmt):
    # raw: answer follows "Answer:" so the trained target is " A"; chat: first token of the model turn is "A"
    s = [" " + l if fmt == "raw" else l for l in LETTERS]
    ids = [tok(x, add_special_tokens=False)["input_ids"] for x in s]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]


@torch.no_grad()
def score(model, tok, inputs, cand, bs):
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))  # length-bucketed batches
    preds = [None] * len(inputs)
    pad = tok.pad_token_id
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(inputs[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):  # right padding; read logits at each row's last real token
            ids[r, :len(inputs[i])] = torch.tensor(inputs[i]); att[r, :len(inputs[i])] = 1
        ids, att = ids.to(model.device), att.to(model.device)
        h = model(input_ids=ids, attention_mask=att, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
        last = att.sum(1) - 1  # last real (non-pad) token of each row
        # project only that position through the (tied) LM head, only for the 5 candidate rows
        W = model.get_output_embeddings().weight[cand]
        opt = (h[torch.arange(len(idx), device=h.device), last] @ W.T).float()
        for r, i in enumerate(idx):
            preds[i] = opt[r].tolist()
        if (b // bs) % 20 == 0:
            done = b + len(idx)
            print(f"  {done}/{len(inputs)}  {(time.time()-t0)/done:.2f}s/ex", flush=True)
    return preds


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):  # exact two-sided binomial test on discordant pairs
    n01 = sum(1 for x, y in zip(a, b) if not x and y); n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10; k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/gemma-3-1b-it",
                    help="google/gemma-3-1b-it if your HF account has accepted the Gemma license")
    ap.add_argument("--adapter", default="lora_training/checkpoint-5625")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32

    ds = load_dataset("coastalcph/lex_glue", "case_hold")[args.split]
    if args.limit: ds = ds.select(range(args.limit))
    gold = ds["label"]
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    print(f"{len(ds)} examples from {args.split}; device={dev}")

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(dev).eval()
    runs = {}
    for name, fmt in [("base_raw", "raw"), ("base_chat", "chat")]:
        print(f"== {name}"); runs[name] = (fmt, score(model, tok, build_inputs(tok, ds, fmt), letter_ids(tok, fmt), args.bs))
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    print("== finetuned_raw"); runs["finetuned_raw"] = ("raw", score(model, tok, build_inputs(tok, ds, "raw"), letter_ids(tok, "raw"), args.bs))

    os.makedirs(args.out, exist_ok=True)
    summary, correct = {}, {}
    for name, (fmt, sc) in runs.items():
        pred = [max(range(5), key=lambda j: s[j]) for s in sc]
        correct[name] = [p == g for p, g in zip(pred, gold)]
        k = sum(correct[name]); lo, hi = wilson(k, len(gold))
        dist = [pred.count(j) / len(pred) for j in range(5)]
        summary[name] = {"prompt_format": fmt, "accuracy": k / len(gold), "ci95": [lo, hi], "n": len(gold),
                         "pred_distribution": dict(zip(LETTERS, dist))}
        with open(f"{args.out}/{name}_predictions.jsonl", "w") as f:
            for i, (s, p, g) in enumerate(zip(sc, pred, gold)):
                f.write(json.dumps({"idx": i, "scores": s, "pred": LETTERS[p], "gold": LETTERS[g]}) + "\n")
    for b in ["base_raw", "base_chat"]:
        n01, n10, p = mcnemar(correct[b], correct["finetuned_raw"])
        summary[f"mcnemar_finetuned_vs_{b}"] = {"ft_only_correct": n01, "base_only_correct": n10, "p_value": p}
    summary["config"] = vars(args)
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
