from __future__ import annotations
import argparse
import json
import pathlib
import random

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--out', default='data/prompts.jsonl')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-chars', type=int, default=2000, help='skip very long prompts (cost control)')
    args = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceH4/ultrafeedback_binarized', split='train_prefs')
    prompts = sorted({r['prompt'].strip() for r in ds if 0 < len(r['prompt'].strip()) <= args.max_chars})
    random.Random(args.seed).shuffle(prompts)
    sel = prompts[:args.n]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join((json.dumps({'prompt': p}) for p in sel)))
    print(f'wrote {len(sel)} prompts to {out}')
if __name__ == '__main__':
    main()
