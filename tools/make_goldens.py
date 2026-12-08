#!/usr/bin/env python3
"""Build an fp32 golden set for the certified rerank corpus.

Loads the official checkpoint in fp32 on CPU with HF transformers — no
packing, no plan cache, one (query, document) pair per forward — and records
the reference margin logit(yes) - logit(no) at the answer position for every
document. Two frames are scored per document so engine deltas can be split
into numerics (chat frame vs chat frame fp32) and framing (vs the HF
canonical Instruct/Query/Document recipe from the model card).

  python3 tools/make_goldens.py --model-dir /path/to/qwen3-reranker-4b \
    --corpus bench/rerank_corpus.json --out goldens/rerank_corpus_fp32.json
"""
import argparse, hashlib, json, math, platform, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--instruction",
                    default="Given a web search query, retrieve relevant passages that answer the query")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    corpus = json.load(open(a.corpus))
    cfg = json.load(open(a.model_dir + "/1_LogitScore/config.json"))
    yes, no = int(cfg["true_token_id"]), int(cfg["false_token_id"])

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.float32)
    model.eval()

    def score(text):
        ids = tok(text, return_tensors="pt").to("cpu")
        with torch.no_grad():
            logits = model(**ids).logits[0, -1]
        m = float(logits[yes] - logits[no])
        return ids["input_ids"].shape[1], m, 1.0 / (1.0 + math.exp(-m))

    recs = []
    for i, doc in enumerate(corpus["documents"]):
        t0 = time.time()
        canonical = f"Instruct: {a.instruction}\nQuery: {corpus['query']}\nDocument: {doc}"
        c_tok, c_m, c_s = score(canonical)
        # The checkpoint chat template selects roles `query` and `document`;
        # any other role renders those fields empty, so every document would
        # score the same prompt.
        msgs = [{"role": "system", "content": a.instruction},
                {"role": "query", "content": corpus["query"]},
                {"role": "document", "content": doc}]
        chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        h_tok, h_m, h_s = score(chat)
        recs.append({"index": i, "tokens_hf": c_tok, "margin_hf_canonical": round(c_m, 6),
                     "score_hf_canonical": round(c_s, 8), "tokens_chat": h_tok,
                     "margin_chat_frame": round(h_m, 6), "score_chat_frame": round(h_s, 8)})
        print(f"doc {i:>2} tokens {c_tok:>5} margin_hf {c_m:+.4f} margin_chat {h_m:+.4f} ({time.time()-t0:.1f}s)", flush=True)

    out = {
        "provenance": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "engine": "HF transformers fp32 CPU, one pair per forward",
            "torch": torch.__version__,
            "platform": platform.platform(),
            "corpus_sha256": sha256(a.corpus),
            "instruction": a.instruction,
            "yes_token_id": yes, "no_token_id": no,
            "checkpoint": "Qwen/Qwen3-Reranker-4B",
        },
        "results": recs,
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
