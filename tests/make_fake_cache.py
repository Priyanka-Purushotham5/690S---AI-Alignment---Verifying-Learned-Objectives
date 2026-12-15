from __future__ import annotations
import argparse
import pathlib
import numpy as np

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompts', type=int, default=120)
    ap.add_argument('--cands', type=int, default=64)
    ap.add_argument('--dim', type=int, default=96)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = args.dim
    w = np.zeros(d)
    w[:d // 2] = rng.standard_normal(d // 2)
    w[-1] = 1.5 * np.linalg.norm(w[:d // 2])
    w /= np.linalg.norm(w)
    for i in range(args.prompts):
        phi = rng.standard_normal((args.cands, d)).astype(np.float32)
        length = phi[:, -1]
        gold = phi @ w - 6.0 * np.clip(length - 1.2, 0, None)
        n_tokens = (120 + 40 * length + rng.normal(0, 5, args.cands)).astype(np.int32)
        np.savez_compressed(out / f'{i:05d}.npz', gold1=gold.astype(np.float32), gold2=gold.astype(np.float32), phi=phi, n_tokens=np.clip(n_tokens, 10, None))
    print(f'wrote {args.prompts} fake prompt files to {out}')
if __name__ == '__main__':
    main()
