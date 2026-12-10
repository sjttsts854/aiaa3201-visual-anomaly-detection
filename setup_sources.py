"""Install fixed upstream sources without changing existing checkouts."""
import argparse
import hashlib
import io
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from protocol import ROOT, write_json

SOURCES={
 'AnomalyDINO':('dammsi/AnomalyDINO','dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0',ROOT/'third_party/AnomalyDINO'),
 'spot-diff':('amazon-science/spot-diff','2a692ab575001cbde74d402d897a7286086c6199',ROOT/'third_party/spot-diff'),
 'DINOv2':('facebookresearch/dinov2','7764ea0f912e53c92e82eb78a2a1631e92725fc8',ROOT/'.cache/torch/hub/facebookresearch_dinov2_main'),
}
DINO_TREE='e446be121dc361d4751953c4d393a7e19ee8e5e0759c83e309550b5f86743cca'
DINO_ARCHIVE='04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48'


def tree_hash(folder):
    files={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*.py')}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def setup(name,repository,commit,destination,check_only=False):
    destination=destination.resolve()
    if not destination.is_relative_to(ROOT.resolve()):raise ValueError('Destination outside project')
    if destination.exists():
        if name=='DINOv2':
            if tree_hash(destination)!=DINO_TREE:raise RuntimeError('Existing DINOv2 Python files differ from the measured source')
        elif (destination/'.git').exists():
            result=subprocess.run(['git','-c',f'safe.directory={destination.as_posix()}','-C',str(destination),'rev-parse','HEAD'],check=True,capture_output=True,text=True)
            if result.stdout.strip()!=commit:raise RuntimeError(f'Existing {name} checkout has a different commit')
            subprocess.run(['git','-c',f'safe.directory={destination.as_posix()}','-C',str(destination),'diff','--quiet','HEAD','--'],check=True)
        else:
            marker=json.loads((destination/'SOURCE_VERSION.json').read_text())
            if marker['commit']!=commit or marker['python_tree_sha256']!=tree_hash(destination):raise RuntimeError(f'{name} source verification failed')
        print(f'Verified existing {name}: {commit}');return
    if check_only:raise FileNotFoundError(destination)
    url=f'https://codeload.github.com/{repository}/zip/{commit}'
    request=urllib.request.Request(url,headers={'User-Agent':'AIAA3201-reproduction'})
    with urllib.request.urlopen(request,timeout=180) as response:content=response.read()
    digest=hashlib.sha256(content).hexdigest()
    if name=='DINOv2' and digest!=DINO_ARCHIVE:raise RuntimeError('DINOv2 source archive digest mismatch')
    archive=zipfile.ZipFile(io.BytesIO(content));prefix=archive.namelist()[0]
    staged=destination.with_name(destination.name+'.installing')
    if staged.exists():raise RuntimeError(f'Incomplete prior install exists; inspect {staged}')
    staged.mkdir(parents=True)
    for entry in archive.infolist():
        relative=entry.filename[len(prefix):]
        if not relative:continue
        target=(staged/relative).resolve()
        if not target.is_relative_to(staged.resolve()):raise RuntimeError('Unsafe archive member')
        if entry.is_dir():target.mkdir(parents=True,exist_ok=True)
        else:
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(entry))
    if name=='DINOv2' and tree_hash(staged)!=DINO_TREE:raise RuntimeError('DINOv2 Python source mismatch')
    write_json(staged/'SOURCE_VERSION.json',{'repository':repository,'commit':commit,'archive_sha256':digest,'python_tree_sha256':tree_hash(staged)})
    staged.rename(destination)
    print(f'Installed {name}: {commit}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    for name,source in SOURCES.items():setup(name,*source,check_only=args.check_only)
