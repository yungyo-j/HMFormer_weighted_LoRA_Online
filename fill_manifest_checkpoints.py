"""Populate online manifest with REAL checkpoint paths from 1103 weight branch_weights.csv.

Example:
  python fill_manifest_checkpoints.py --template online_weight_manifest.example.json \
      --weight-results ./weight_results/bw_nonneg_step_initk2 \
      --output online_weight_manifest.json
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', default='online_weight_manifest.example.json')
    ap.add_argument('--weight-results', required=True,
                    help='Exact branch-weight mode dir with seed_<seed>/branch_weights.csv')
    ap.add_argument('--output', default='online_weight_manifest.json')
    args = ap.parse_args()
    template = Path(args.template).resolve()
    base = Path(args.weight_results).resolve()
    out = Path(args.output).resolve()
    manifest = json.loads(template.read_text(encoding='utf-8'))
    missing = []
    for job in manifest['jobs']:
        source = job['source_dataset']
        K = int(job['model']['fusion'])
        pred = int(job['model']['pred_len'])
        for seed in job['seeds']:
            path = base/f'seed_{seed}'/'branch_weights.csv'
            if not path.is_file():
                missing.append(f'{job["id"]} seed{seed}: missing {path}')
                continue
            with path.open(newline='', encoding='utf-8') as f:
                rows = [r for r in csv.DictReader(f)
                        if r['dataset'] == source and int(r['K']) == K and int(r['pred_len']) == pred]
            if not rows:
                missing.append(f'{job["id"]} seed{seed}: no row dataset={source}, K={K}, pred_len={pred}')
                continue
            checkpoint = Path(rows[-1]['checkpoint']).expanduser()
            if not checkpoint.is_absolute():
                checkpoint = (path.parent/checkpoint).resolve()
            if not checkpoint.is_file():
                missing.append(f'{job["id"]} seed{seed}: checkpoint file missing {checkpoint}')
                continue
            job['checkpoint_by_seed'][str(seed)] = str(checkpoint)
            print(f'{job["id"]} seed={seed} ← {checkpoint}')
    if missing:
        raise RuntimeError('Not writing incomplete manifest:\n' + '\n'.join(missing))
    if out.exists():
        raise FileExistsError(f'Output already exists, refusing overwrite: {out}')
    # Keep manifest in same directory as example so relative dataset paths keep same base.
    if out.parent != template.parent:
        raise ValueError('Output manifest must be in the same directory as template (relative target CSV paths)')
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {out} (all checkpoint paths verified)')

if __name__=='__main__':
    main()
