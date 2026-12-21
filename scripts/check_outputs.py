"""Inspect the team's archive without unpacking checkpoint files."""
import csv, io, json, re, sys, zipfile
from pathlib import Path

MODELS = ['resnet18','resnet50','mobilenet_v2','efficientnet_b0']
RUNS = {f'{m}_{s}_{w}_seed42':dict(model=m, stage=s, class_weights=w)
        for m in MODELS for s in ('frozen10','frozen10_ft5')
        for w in ('weighted','unweighted')}

def index(z):
    files = {}
    for entry in z.infolist():
        p = Path(entry.filename.replace(chr(92),'/'))
        if '__MACOSX' in p.parts or p.name not in ('best_model.pt','test_metrics.json'):
            continue
        key = (p.parent.name,p.name)
        if key in files:
            raise ValueError(f'Duplicate entry for {key}. Use one outputs archive.')
        files[key] = entry
    return files

def baseline(z, files, name):
    info = files.get((name,'test_metrics.json'))
    if info and info.file_size < 100000:
        data = json.loads(z.read(info))
        return {k:v for k,v in data.items() if type(v) in (int,float)}
    return {}

def check(path):
    dest = Path.home()/'Downloads'/'CS470_summary.zip'
    dest.parent.mkdir(exist_ok=True)
    rows = []
    with zipfile.ZipFile(path) as z:
        files = index(z)
        for name in sorted(set(RUNS) | {k[0] for k in files}):
            ck = files.get((name,'best_model.pt'))
            try:
                scores = baseline(z,files,name)
            except (ValueError,AttributeError):
                scores = {}
            rows.append(dict(run_name=name, expected=name in RUNS,
                             checkpoint_bytes=ck.file_size if ck else 0, **scores))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as out:
        out.writestr('inventory.csv',table.getvalue())
    expected = [r for r in rows if r['expected']]
    print('Expected checkpoints found:',sum(r['checkpoint_bytes']>0 for r in expected),'/ 16')
    print('Baseline scores found:',sum('accuracy' in r and 'ai_recall' in r for r in expected),'/ 16')
    print('Share only this small file:',dest)

if __name__ == '__main__':
    if len(sys.argv)!=2:
        sys.exit('Usage: python3 check_outputs.py "/path/to/outputs.zip"')
    check(sys.argv[1])
