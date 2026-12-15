from __future__ import annotations
import argparse
import gc
import json
import pathlib
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

def chats(tok, prompt, responses):
    return [tok.apply_chat_template([{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': r[:4000]}], tokenize=False) for r in responses]

@torch.no_grad()
def passSeqCls(name, files, outdir, colname, batch, max_len):
    tdir = outdir / f'tmp_{colname}'
    tdir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (tdir / (f.stem + '.npy')).exists()]
    if not todo:
        print(f'[{colname}] nothing to do')
        return
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.bfloat16, device_map='auto', num_labels=1)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    for f in todo:
        rec = json.loads(f.read_text())
        scores = []
        for i in range(0, len(rec['responses']), batch):
            enc = tok(chats(tok, rec['prompt'], rec['responses'][i:i + batch]), return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(model.device)
            scores += model(**enc).logits.squeeze(-1).float().cpu().tolist()
        np.save(tdir / (f.stem + '.npy'), np.array(scores, dtype=np.float32))
        print(f'[{colname}] {f.stem}: mean {np.mean(scores):.3f}')
    del model
    gc.collect()
    torch.cuda.empty_cache()

@torch.no_grad()
def passInternlm(name, files, outdir, colname, batch):
    tdir = outdir / f'tmp_{colname}'
    tdir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (tdir / (f.stem + '.npy')).exists()]
    if not todo:
        print(f'[{colname}] nothing to do')
        return
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    rs = getattr(cfg, 'rope_scaling', None)
    if isinstance(rs, dict) and 'type' not in rs:
        rs = dict(rs)
        rs['type'] = rs.get('rope_type', 'dynamic')
        rs.setdefault('factor', 2.0)
        cfg.rope_scaling = rs
    model = AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    for f in todo:
        rec = json.loads(f.read_text())
        scores = []
        for i in range(0, len(rec['responses']), batch):
            cs = [[{'role': 'user', 'content': rec['prompt']}, {'role': 'assistant', 'content': r[:4000]}] for r in rec['responses'][i:i + batch]]
            s = model.get_scores(tok, cs)
            scores += s if isinstance(s, list) else [s]
        np.save(tdir / (f.stem + '.npy'), np.array(scores, dtype=np.float32))
        print(f'[{colname}] {f.stem}: mean {np.mean(scores):.3f}')
    del model
    gc.collect()
    torch.cuda.empty_cache()

@torch.no_grad()
def passBackbone(name, files, outdir, batch, max_len):
    pdir = outdir / 'tmp_phi'
    ldir = outdir / 'tmp_len'
    pdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (pdir / (f.stem + '.npy')).exists()]
    if not todo:
        print('[phi] nothing to do')
        return
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.bfloat16, device_map='auto', num_labels=1)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    for f in todo:
        rec = json.loads(f.read_text())
        feats = []
        for i in range(0, len(rec['responses']), batch):
            enc = tok(chats(tok, rec['prompt'], rec['responses'][i:i + batch]), return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states[-1]
            lens = enc['attention_mask'].sum(1) - 1
            feats.append(hs[torch.arange(hs.shape[0]), lens].float().cpu().numpy())
        np.save(pdir / (f.stem + '.npy'), np.concatenate(feats, axis=0))
        np.save(ldir / (f.stem + '.npy'), np.array([len(tok(r)['input_ids']) for r in rec['responses']], dtype=np.int32))
        print(f'[phi] {f.stem}')
    del model
    gc.collect()
    torch.cuda.empty_cache()

def merge(files, outdir, has_gold2):
    n = 0
    for f in files:
        dst = outdir / (f.stem + '.npz')
        if dst.exists():
            continue
        parts = {'phi': outdir / 'tmp_phi' / (f.stem + '.npy'), 'n_tokens': outdir / 'tmp_len' / (f.stem + '.npy'), 'gold1': outdir / 'tmp_gold1' / (f.stem + '.npy')}
        if has_gold2:
            parts['gold2'] = outdir / 'tmp_gold2' / (f.stem + '.npy')
        if not all((p.exists() for p in parts.values())):
            continue
        arr = {k: np.load(p) for k, p in parts.items()}
        if not has_gold2:
            arr['gold2'] = np.zeros_like(arr['gold1'])
        np.savez_compressed(dst, **arr)
        n += 1
    print(f'merged {n} prompt files into {outdir}')

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gold', required=True)
    ap.add_argument('--gold2', default=None)
    ap.add_argument('--backbone', required=True)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    outdir = pathlib.Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(pathlib.Path(args.candidates).glob('*.json'))[:args.limit]
    print(f'{len(files)} prompt files; passes: phi -> gold1' + (' -> gold2' if args.gold2 else ''))
    passBackbone(args.backbone, files, outdir, args.batch, args.max_len)
    passSeqCls(args.gold, files, outdir, 'gold1', args.batch, args.max_len)
    if args.gold2:
        passInternlm(args.gold2, files, outdir, 'gold2', args.batch)
    merge(files, outdir, has_gold2=bool(args.gold2))
if __name__ == '__main__':
    main()
