"""Make a relocatable source-only ZIP and relative-path integrity manifest.

Maintainer utility, not part of training. Never includes local data or environments.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','.venv','.da3_venv','.cache','__pycache__','.pytest_cache','outputs','build','dist',
      'logs','models','prepared','validation','.torch_extensions'}
SKIP_FILES={'README_LOCAL.md','LOCAL_VALIDATION.json','local_env.sh','run_local_smoke.py'}
TOP_DIRS={'arguments','configs','docs','evaluation_backend','gaussian_renderer','licenses',
          'lpipsPyTorch','scene','scripts','submodules','tests','utils','third_party'}


def inventory():
    paths=[]
    for directory,dirs,files in os.walk(ROOT):
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.endswith('.egg-info')
                      and (Path(directory)!=ROOT or d in TOP_DIRS))
        for name in sorted(files):
            path=Path(directory)/name;relative=path.relative_to(ROOT)
            if name=='MANIFEST.json' or name in SKIP_FILES or path.suffix in ('.pyc','.so','.o','.a','.log'):
                continue
            if len(relative.parts)==1 and path.suffix not in ('.py','.sh','.md','.txt','.yml','.yaml','.cu','.cpp','.h','.cuh') and name not in {'.gitignore','.dockerignore','Dockerfile'}:
                continue
            if relative.parts[0]=='configs' and name not in ('method.json','scenes.example.json'):
                continue
            if path.is_symlink():raise ValueError('Source archive must not contain symlinks')
            if path.suffix in ('.ply','.pth','.pt','.npy','.npz','.mp4','.png','.jpg','.zip'):
                raise ValueError('Unexpected data or artifact in source tree: '+str(relative))
            if b'\0' in path.read_bytes():raise ValueError('Unexpected binary: '+str(relative))
            paths.append(path)
    return sorted(paths)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'PNFSurf_sourcecode.zip')
    parser.add_argument('--manifest-only',action='store_true',help='Regenerate inventory and audit without building a ZIP')
    args=parser.parse_args();output=args.output.resolve()
    if not args.manifest_only and (output.exists() or output.with_suffix('.zip.sha256').exists()):
        parser.error('Refusing to overwrite an existing archive/checksum; choose another --output')
    if ROOT==output.parent or ROOT in output.parents:
        parser.error('Write the archive outside the source package')
    paths=inventory()
    manifest=dict(name='PNFSurf_sourcecode',schema=1,personal_runtime_data_included=False,
        initialization_included=True,third_party_license_notices_preserved=True,
        files_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (ROOT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    sys.path.insert(0,str(ROOT))
    from scripts.validate_package import source_checks
    source_checks()
    if args.manifest_only:
        print(json.dumps(dict(files=len(paths),source_checks='passed'),indent=2))
        return
    temporary=output.with_suffix('.zip.partial')
    if temporary.exists():parser.error('Partial archive already exists; inspect it first')
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for path in sorted(paths+[ROOT/'MANIFEST.json']):
                info=zipfile.ZipInfo('PNFSurf_sourcecode/'+str(path.relative_to(ROOT)),date_time=(1980,1,1,0,0,0))
                info.create_system=3;info.external_attr=(0o100755 if path.suffix=='.sh' else 0o100644)<<16
                info.compress_type=zipfile.ZIP_DEFLATED
                archive.writestr(info,path.read_bytes())
        with zipfile.ZipFile(temporary) as archive:
            bad=archive.testzip()
            if bad:raise RuntimeError('ZIP checksum failure: '+bad)
        os.replace(temporary,output)
    finally:
        if temporary.exists():temporary.unlink()
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(digest+'  '+output.name+'\n')
    print(json.dumps(dict(archive=str(output),bytes=output.stat().st_size,sha256=digest,files=len(paths)+1),indent=2))


if __name__=='__main__':main()
