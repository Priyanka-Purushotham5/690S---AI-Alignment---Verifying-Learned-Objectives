from __future__ import annotations
import argparse
import json
import pathlib

def readPrompts(path: str, limit: int | None) -> list[str]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line)['prompt'])
            if limit and len(out) >= limit:
                break
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--vllm', action='store_true')
    ap.add_argument('--batch', type=int, default=64, help='completions per forward pass (HF path)')
    args = ap.parse_args()
    outdir = pathlib.Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    prompts = readPrompts(args.prompts, args.limit)
    if args.vllm:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, dtype='bfloat16')
        sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens)
        todo = [(i, p) for i, p in enumerate(prompts) if not (outdir / f'{i:05d}.json').exists()]
        chunk = 16
        for s0 in range(0, len(todo), chunk):
            part = todo[s0:s0 + chunk]
            outs = llm.chat([[{'role': 'user', 'content': p}] for _, p in part], sp)
            for (i, p), o in zip(part, outs):
                (outdir / f'{i:05d}.json').write_text(json.dumps({'prompt': p, 'responses': [c.text for c in o.outputs]}))
            print(f'[vllm] wrote {min(s0 + chunk, len(todo))}/{len(todo)} prompts', flush=True)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map='auto')
    model.eval()
    for i, p in enumerate(prompts):
        fp = outdir / f'{i:05d}.json'
        if fp.exists():
            continue
        msgs = [{'role': 'user', 'content': p}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt').to(model.device)
        responses: list[str] = []
        with torch.no_grad():
            while len(responses) < args.n:
                k = min(args.batch, args.n - len(responses))
                out = model.generate(ids.repeat(k, 1), do_sample=True, temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
                responses += tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
        fp.write_text(json.dumps({'prompt': p, 'responses': responses}))
        print(f'[{i + 1}/{len(prompts)}] {fp.name}: {len(responses)} responses')
if __name__ == '__main__':
    main()
