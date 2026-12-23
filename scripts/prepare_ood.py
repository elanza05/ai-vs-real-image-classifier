"""
==============================================================================
CS470 - AI vs. Real Image Classifier | OOD Dataset Preparation (scripts/prepare_ood.py)
==============================================================================
Author: Walid ELMellouki
Edited: Evan Lanza

What this file does:
    Downloads and samples 50 paired real photographs and FLUX.1-schnell
    synthetic images (10 pairs per semantic category: animals, food, city,
    nature, people) from the Hugging Face dataset
    `Shanmuk4622/ai-detection-dataset-v2` using a fixed seed (42), resizes
    each image to 224x224 RGB bilinearly, checks for duplicate pixel hashes,
    and exports the dataset (`real/`, `flux_schnell/`, `metadata.csv`,
    `source.txt`, and `preview.jpg`).

Note on edits:
    Refactored `main()` from writing to `~/Downloads/dataset/ood` and
    creating `~/Downloads/CS470_review.zip` to use repo-relative paths:
    saves the OOD image dataset to `../dataset/ood/` and copies the review
    artifacts (`metadata.csv`, `source.txt`, `preview.jpg`) directly into
    `outputs/ood_results/` for GitHub reproducibility. All edited sections
    are marked below.
==============================================================================
"""

# === EDITED: Removed unused `zipfile` import and added `shutil` ===
import csv
import hashlib
import io
import random
import re
import shutil
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
# === END EDITED ===

# === EDITED: Added repo-relative paths for ../dataset/ood and outputs/ood_results ===
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT.parent / "dataset"
DEFAULT_OOD_DIR = DEFAULT_DATASET_DIR / "ood"
DEFAULT_REVIEW_DIR = REPO_ROOT / "outputs" / "ood_results"
# === END EDITED ===

# Hugging Face dataset repository and keyword lists for caption-based category matching
REPO = 'Shanmuk4622/ai-detection-dataset-v2'
KEYS = {
    'animals':'dog puppy cat kitten bear horse zebra giraffe elephant cow sheep bird duck monkey panda tiger lion deer fox rabbit goat penguin fish butterfly squirrel owl leopard frog turtle snake lizard wolf insect parrot eagle seal dolphin shark rooster chicken eagle',
    'food':'pizza sandwich burger hamburger hotdog pasta cake donut doughnut banana apple broccoli salad meal food dish dessert sushi bread pastry pancake fruit vegetable soup rice cheese meat noodle strawberry carrot chocolate cookie breakfast lunch dinner waffle steak',
    'city':'city street road town traffic bus train building skyscraper downtown taxi truck sidewalk urban intersection crosswalk highway motorcycle bridge tower tram skyline architecture',
    'nature':'mountain forest beach ocean lake river waterfall landscape tree flower sunset valley pond hill park garden rock cliff coast desert meadow island wave woodland jungle waterfall stream canyon glacier sea snow waterfall',
    'people':'man woman boy girl child person people crowd player kid men women couple baby skier surfer rider gentleman lady'
}


# Assign a semantic category based on the first keyword match in the image prompt
def category(prompt):
    for cat, words in KEYS.items():
        if re.search(r'\b(?:'+'|'.join(words.split())+r')s?\b',prompt.lower()):
            return cat


# Query Hugging Face Hub for parquet shards and return a streaming batch reader
def fetch():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(REPO)
    names = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet'))
    ai = [n for n in names if n.startswith(('data/flux_schnell/','flux_schnell/'))]
    real = [n for n in names if n.startswith(('real/','data/real/'))]
    if not ai or not real:
        raise RuntimeError('Dataset layout changed. Check the Hugging Face file list.')
    def read(path, columns):
        print('Reading',path,flush=True)
        local=hf_hub_download(REPO,path,repo_type='dataset',revision=info.sha)
        file=pq.ParquetFile(local)
        if not set(columns)<=set(file.schema_arrow.names):
            raise ValueError('Unexpected fields: '+str(file.schema_arrow.names))
        for batch in file.iter_batches(batch_size=16,columns=columns):
            yield from batch.to_pylist()
    return info.sha, ai, real, read


# Decode raw image bytes into RGB, validate minimum resolution, and resize to 224x224 bilinearly
def decode(row):
    data=row['image']
    if isinstance(data,dict):
        data=data['bytes']
    with Image.open(io.BytesIO(data)) as im:
        im=im.convert('RGB')
        if im.width<224 or im.height<224:
            raise ValueError('Unexpectedly small source image')
        return im.resize((224,224), Image.Resampling.BILINEAR)


# Sample 10 matched real/FLUX.1-schnell pairs per category with seed=42 and SHA-256 deduplication
def collect(ai, real, read, work):
    # Keep a bounded number of candidates. Read the source in a fixed order.
    rnd=random.Random(42)
    ai=ai.copy()
    rnd.shuffle(ai)
    candidates={}
    counts=dict.fromkeys(KEYS,0)
    for path in ai:
        for r in read(path,['source_real_id','image_id','label','generator','prompt','image']):
            key=r['source_real_id']
            prompt=r['prompt'] or ''
            cat=category(prompt)
            if not cat or counts[cat]>=24 or key in candidates:
                continue
            if int(r['label'])!=1 or r['generator']!='flux_schnell':
                raise ValueError('Unexpected synthetic label')
            tmp=work/f'candidate{len(candidates)}.png'
            decode(r).save(tmp)
            candidates[key]=(cat,tmp,prompt,r['image_id'])
            counts[cat]+=1
        if min(counts.values())>=16:
            break
    print('Candidate pairs:',counts,flush=True)
    if min(counts.values())<10:
        raise ValueError('Too few caption matches.')
    selected={k:[] for k in KEYS}
    seen=set()
    for path in real:
        for r in read(path,['image_id','label','image','source_dataset']):
            key=r['image_id']
            if key not in candidates:
                continue
            cat,tmp,prompt,aid=candidates.pop(key)
            if len(selected[cat])>=10:
                continue
            if int(r['label'])!=0:
                raise ValueError('Unexpected real label')
            photo=decode(r)
            with Image.open(tmp) as img:
                synth=img.copy()
            hashes={hashlib.sha256(i.tobytes()).hexdigest() for i in (photo,synth)}
            if len(hashes)!=2 or hashes & seen:
                continue
            seen.update(hashes)
            selected[cat].append((key,aid,prompt,photo,synth,r['source_dataset']))
        print('Matched', {k:len(v) for k,v in selected.items()},flush=True)
        if all(len(v)==10 for v in selected.values()):
            return selected
    raise ValueError('Insufficient matched pairs. Send the category counts.')


# Save real/ and flux_schnell/ PNGs, metadata.csv, source.txt, and contact-sheet preview.jpg
def export(selected,rev,folder):
    for g in ['real','flux_schnell']:
        (folder/g).mkdir(parents=True)
    board=Image.new('RGB',(1240,1420),'white')
    draw=ImageDraw.Draw(board)
    draw.text((12,8),'CS470   /   Each pair shows a real photo on the left and FLUX.1-schnell on the right. Check categories before evaluation.',fill='black')
    rows=[]
    for col,(cat,items) in enumerate(selected.items()):
        draw.text((col*248+10,34),cat.upper(),fill='black')
        for j,(key,aid,prompt,photo,synth,source) in enumerate(items,1):
            x=col*248+8
            y=56+(j-1)*136
            draw.text((x,y),f'{cat} {j:02}',fill='black')
            for pos,(im,gen,label,ident) in enumerate([(photo,'real','real',key),(synth,'flux_schnell','ai_generated',aid)]):
                rel=f'{gen}/{cat}_{j:02}.png'
                im.save(folder/rel)
                board.paste(im.resize((112,112)),(x+pos*116,y+15))
                rows.append([rel,gen,label,cat,ident,key,source,prompt,hashlib.sha256(im.tobytes()).hexdigest()])
    with (folder/'metadata.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow('filepath generator label category image_id source_real_id photo_source prompt rgb_sha256'.split())
        writer.writerows(rows)
    (folder/'source.txt').write_text(f'https://huggingface.co/datasets/{REPO}/tree/{rev}\nNon-commercial research. See source terms for underlying photos. Real COCO/ImageNet photos paired with FLUX.1-schnell from shared captions. RGB resized to 224 square, bilinear. Caption-based convenience sample with seed 42. Original project overlap unverified.\n')
    board.save(folder/'preview.jpg',quality=92)


# Entry point: build ../dataset/ood/ and copy review files directly into outputs/ood_results/
# === EDITED: Replaced ~/Downloads and CS470_review.zip with repo-relative paths ===
def main():
    root = DEFAULT_DATASET_DIR
    root.mkdir(parents=True, exist_ok=True)
    dest = DEFAULT_OOD_DIR
    review_dir = DEFAULT_REVIEW_DIR
    if dest.exists():
        raise SystemExit(f'Existing ood directory found at {dest}. Stopping to preserve it.')
    rev, ai, real, read = fetch()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        selected = collect(ai, real, read, work)
        export(selected, rev, work/'ood')
        (work/'ood').rename(dest)
    review_dir.mkdir(parents=True, exist_ok=True)
    for name in ['metadata.csv', 'source.txt', 'preview.jpg']:
        shutil.copy2(dest/name, review_dir/name)
    print('Ready for review: 50 real + 50 FLUX images')
    print('Dataset saved to:', dest)
    print('Review files copied to:', review_dir)
# === END EDITED ===


if __name__=='__main__':
    main()