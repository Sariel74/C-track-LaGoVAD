"""Fetch a person-disjoint subset of KTH action data for query-controlled evaluation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.request import Request, urlopen
from zipfile import ZipFile

SOURCE='https://www.csc.kth.se/cvap/actions/'
SIZES={'walking':242442411,'jogging':168961290,'running':149756643}
GROUPS={'dev':(19,20,21,23,24,25,1,4),'holdout':(22,2,3,5,6,7,8,9,10)}
SCENE='d1'


class SparseZip(io.RawIOBase):
    def __init__(self, url, length):
        self.url=url
        self.length=length
        self.position=0
        self.transferred=0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position=(0,self.position,self.length)[whence]+offset
        if self.position<0:
            raise OSError('Negative seek')
        return self.position

    def read(self, count=-1):
        if count<0:
            count=self.length-self.position
        count=min(count,self.length-self.position)
        if count<=0:
            return b''
        if count>12_000_000 or self.transferred+count>65_000_000:
            raise OSError('KTH range budget exceeded')
        end=self.position+count-1
        headers={'Range':f'bytes={self.position}-{end}','Accept-Encoding':'identity'}
        with urlopen(Request(self.url,headers=headers),timeout=20) as response:
            if (response.status!=206 or response.headers.get('Content-Range')!=f'bytes {self.position}-{end}/{self.length}'
                    or response.headers.get('Content-Encoding','identity')!='identity'):
                raise OSError('KTH source did not return the requested range')
            data=response.read(count+1)
        if len(data)!=count:
            raise OSError('Incomplete KTH range')
        self.position+=count
        self.transferred+=count
        return data


def stage(action, root, spans):
    rows=[]
    remote=SparseZip(SOURCE+action+'.zip',SIZES[action])
    with ZipFile(remote) as archive:
        index={PurePosixPath(member.filename).name:member for member in archive.infolist()}
        for split,subjects in GROUPS.items():
            for subject in subjects:
                stem=f'person{subject:02d}_{action}_{SCENE}'
                member=index[stem+'_uncomp.avi']
                file=root/'videos'/member.filename.rsplit('/',1)[-1]
                if file.exists():
                    data=file.read_bytes()
                    import zlib
                    if len(data)!=member.file_size or zlib.crc32(data)!=member.CRC:
                        raise ValueError(f'Cached checksum mismatch: {file.name}')
                else:
                    data=archive.read(member)
                    temp=file.with_suffix('.partial'); temp.write_bytes(data); temp.replace(file)
                rows.append({'clip':stem,'video':file.name,'action':action,'split':split,'subject':subject,
                             'spans_original_1_based_closed':spans[stem], 'bytes':len(data),
                             'crc32':f'{member.CRC:08x}','sha256':hashlib.sha256(data).hexdigest()})
                print('KTH media',action,split,subject,len(data),flush=True)
    print('KTH transferred',action,remote.transferred,flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=args.output.resolve()
    (root/'videos').mkdir(parents=True,exist_ok=True)
    with urlopen(SOURCE+'00sequences.txt',timeout=20) as response:
        raw=response.read(100_001)
    if not 0<len(raw)<=100_000:
        raise OSError('Unexpected KTH annotation size')
    spans={}
    for line in raw.decode('latin-1').splitlines():
        match=re.match(r'(person\d{2}_[a-z]+_d[1-4])\s+frames\s+(.*)',line)
        if match:
            spans[match[1]]=[list(map(int, pair)) for pair in re.findall(r'(\d+)\s*-\s*(\d+)',match[2])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(stage,action,root,spans) for action in SIZES]
        rows=[row for job in jobs for row in job.result()]
    assert len(rows)==51 and len({row['clip'] for row in rows})==51
    (root/'manifest.json').write_text(json.dumps({'source':SOURCE,'annotation_sha256':hashlib.sha256(raw).hexdigest(),
        'rows':rows},indent=2)+'\n',encoding='utf-8')
    print(Counter(row['split'] for row in rows),flush=True)


if __name__=='__main__':
    main()
