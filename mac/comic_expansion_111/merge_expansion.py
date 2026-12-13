#!/usr/bin/env python3
"""Add 42 new cover classes to a copy of the 69-class project, or finish the 101-class expansion."""
import csv, shutil, sys, hashlib
from pathlib import Path
package=Path(__file__).resolve().parent
root=Path(sys.argv[1]).expanduser().resolve() if len(sys.argv)>1 else Path.cwd()
grouped=root/'dataset'/'grouped'; source=root/'dataset'/'Comic_Photos'
metadata=root/'comic_metadata.csv'; labels=root/'comic_labels.csv'
def ids(n): return {f'comic_{i:03d}' for i in range(1,n+1)}
def read(path):
 with path.open(newline='',encoding='utf-8-sig') as f:
  r=csv.DictReader(f); return r.fieldnames,list(r)
def write(path,fields,rows):
 tmp=path.with_suffix('.merge_tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 tmp.replace(path)
def images(folder): return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'})
def same(a,b): return hashlib.sha256(a.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest()
actual={p.name for p in grouped.iterdir() if p.is_dir() and p.name.startswith('comic_')}
if actual==ids(69): count=69; old_n=212
elif actual==ids(101): count=101; old_n=303
else: raise SystemExit('Expected original 69 or previously expanded 101 classes. No changes made.')
assert source.is_dir() and metadata.is_file() and labels.is_file()
assert sum(len(images(grouped/c)) for c in actual)==old_n, 'Photo count mismatch'
mf,oldmeta=read(metadata); nf,newmeta=read(package/'metadata.csv'); lf,oldlabels=read(labels)
assert set(mf)==set(nf) and set(lf)=={'class_id','filename'}, 'CSV schema mismatch'
assert len(oldmeta)==count and {r['class_id'] for r in oldmeta}==actual
assert len(oldlabels)==old_n and {(r['class_id'],r['filename']) for r in oldlabels}=={(c,p.name) for c in actual for p in images(grouped/c)}
assert len(newmeta)==42 and {r['class_id'] for r in newmeta}==ids(111)-ids(69)
planned=[]
for folder in sorted((package/'ready').iterdir()):
 assert folder.name in ids(111)-ids(69) and len(images(folder))==3
 if folder.name in actual:
  for p in images(grouped/folder.name):
   assert (folder/p.name).exists() and same(p,folder/p.name), f'Existing class differs: {p}'
 for p in images(folder):
  dest=grouped/folder.name/p.name; original=source/p.name
  if dest.exists():
   assert same(dest,p) and original.exists() and same(original,p)
   continue
  assert not original.exists(), f'Filename collision: {original}'
  planned.append((folder.name,p))
assert len(planned)==338-old_n
assert len({p.name for c,p in planned})==len(planned)
# All checks complete before copying. Existing model and split files are untouched.
for c,p in planned:
 (grouped/c).mkdir(exist_ok=True)
 shutil.copy2(p,grouped/c/p.name); shutil.copy2(p,source/p.name)
write(metadata,mf,oldmeta+[r for r in newmeta if r['class_id'] not in actual])
write(labels,lf,oldlabels+[{'class_id':c,'filename':p.name} for c,p in planned])
assert {p.name for p in grouped.iterdir() if p.is_dir() and p.name.startswith('comic_')}==ids(111)
assert sum(len(images(grouped/c)) for c in ids(111))==338
print(f'Added {len(planned)} photos to the {count}-class project.')
print('Merged: 111 classes, 338 photographs.')
print('Existing models, results, and split files were not changed.')
if (root/'pending_new_comics').exists(): print('Old pending_new_comics folder retained as an archive; do not train from it.')
print('Next: update training and split scripts before retraining.')
