"""Seal a future external chemistry holdout by source version and whole chemical system."""
from pathlib import Path
import json
import sys
import zipfile
from partitions import digest

def reserve(source,dest):
    sha=digest(source)
    if sha!='d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6':
        raise ValueError('Unexpected JARVIS version')
    with zipfile.ZipFile(source) as archive:
        rows=json.loads(archive.read('jdft_3d-12-12-2022.json'))
    ids=sorted(row['jid'] for row in rows if set(row['atoms']['elements'])=={'Ca','Si'})
    assert len(set(ids))==len(ids)==14
    with dest.open('x') as stream:
        json.dump(dict(source_sha256=sha,excluded_system='Ca-Si',role='future_external_only',ids=ids),stream,indent=2)
    print('Reserved',len(ids),'IDs, no target fields selected. SHA256',digest(dest))

if __name__=='__main__':
    reserve(*map(Path,sys.argv[1:]))
