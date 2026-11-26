"""Stage only the pinned UCF test MP4 members using exact ZIP64 HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
from time import monotonic
from urllib.request import Request, urlopen
import zlib

URL = 'https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip'
TOTAL = 102957372377
DIRECTORY = (102957067479, 304800)
DIR_SHA = '8413164c77f1176c7ecd565edc4fe4ca1cc92193bda6e0f5d5fdff5d22e0fa12'
ANNO_SHA = '64b8886b94897c681c4b21fdb46072e1ca4901a1157a3d2fe5077afd304ae1fe'
SPLIT_SHA = 'afcb2a6bffe7286607e08c864425964d8784cbd5b1f263e03b76025e11548de7'
FIRST = 'Normal_Videos_881_x264.mp4'


def response(start, size):
    end = start + size - 1
    if not (0 <= start <= end < TOTAL and size <= 350_000_000):
        raise ValueError(f'Invalid range {start}-{end}')
    expected = f'bytes {start}-{end}/{TOTAL}'
    req = Request(URL, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
    stream = urlopen(req, timeout=55)
    if (stream.status != 206 or stream.headers.get('Content-Range') != expected
            or stream.headers.get('Content-Encoding', 'identity') != 'identity'
            or stream.headers.get('Content-Length', str(size)) != str(size)):
        info = (stream.status, stream.headers.get('Content-Range'), stream.headers.get('Content-Length'))
        stream.close()
        raise RuntimeError(f'Unexpected response {info}; expected {expected} ({size} bytes)')
    return stream


def read_range(start, size):
    with response(start, size) as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise OSError(f'Range {start} yielded {len(data)}/{size} bytes')
    return data


def select(directory, targets):
    position = 0
    found = {}
    while position < len(directory):
        head = struct.unpack_from('<4s6H3L5H2L', directory, position)
        if head[0] != b'PK\x01\x02':
            raise ValueError(f'Bad directory member at {position}')
        name_size, extra_size, comment_size = head[10:13]
        start = position + 46
        name = directory[start:start+name_size].decode('utf-8')
        end = start + name_size
        extra = directory[end:end+extra_size]
        position = end + extra_size + comment_size
        if name not in targets:
            continue
        packed, plain, offset = head[8], head[9], head[-1]
        while extra:
            tag, size = struct.unpack_from('<HH', extra)
            value, extra = extra[4:4+size], extra[4+size:]
            if tag == 1:
                values = iter(struct.unpack('<'+'Q'*(len(value)//8), value[:len(value)//8*8]))
                if plain == 0xffffffff:
                    plain = next(values)
                if packed == 0xffffffff:
                    packed = next(values)
                if offset == 0xffffffff:
                    offset = next(values)
        if name in found or head[4] not in (0, 8) or head[3] & 1:
            raise ValueError(f'Duplicate or unsupported ZIP member: {name}')
        found[name] = (packed, plain, offset, head[7], head[4])
    if found.keys() != targets:
        raise ValueError(f'Missing ZIP members: {targets - found.keys()}')
    return found


def stage(member, entry, target):
    packed, plain, offset, expected_crc, method = entry
    t0 = monotonic()
    cached = target.is_file()
    partial = target.with_suffix('.mp4.partial')
    source = target if cached else partial
    ranges = []
    if not cached:
        h = struct.unpack('<4s5H3L2H', read_range(offset, 30))
        if h[0] != b'PK\x03\x04' or h[3] != method or h[2] & 1:
            raise ValueError(f'ZIP local header mismatch for {member}')
        ranges.append([offset, offset+29])
        amount = sum(h[-2:])
        start = offset+30
        codec = zlib.decompressobj(-15) if method == 8 else None
        consumed = 0
        with partial.open('wb') as output:
            while consumed < packed:
                prefix = amount if consumed == 0 else 0
                chunk_size = min(packed-consumed, 96_000_000-prefix)
                chunk_start = start if prefix else start+amount+consumed
                ranges.append([chunk_start, chunk_start+prefix+chunk_size-1])
                with response(chunk_start, prefix+chunk_size) as stream:
                    if prefix:
                        meta = stream.read(prefix)
                        if len(meta) != prefix or meta[:h[-2]].decode() != member:
                            raise ValueError(f'ZIP local name mismatch for {member}')
                    remaining = chunk_size
                    while remaining:
                        chunk = stream.read(min(256*1024, remaining))
                        if not chunk:
                            raise OSError(f'Range truncated at {consumed}/{packed} for {member}')
                        remaining -= len(chunk)
                        consumed += len(chunk)
                        output.write(codec.decompress(chunk) if codec else chunk)
                        if output.tell() > plain:
                            raise ValueError(f'Unexpected uncompressed length for {member}')
                    if stream.read(1):
                        raise ValueError(f'Unexpected extra ZIP bytes for {member}')
            if codec and (not codec.eof or codec.unused_data):
                raise ValueError(f'Invalid Deflate end marker for {member}')
    fetch_seconds = monotonic()-t0
    digest = hashlib.sha256()
    crc = 0
    length = 0
    with source.open('rb') as stream:
        while chunk := stream.read(1024*1024):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
            length += len(chunk)
    if length != plain or crc != expected_crc:
        raise ValueError(f'{member}: actual bytes/CRC={length}/{crc:08x}; expected {plain}/{expected_crc:08x}')
    proc = subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1','-i',str(source),
                           '-map','0:v:0','-progress','pipe:1','-f','null','-'],
                          capture_output=True,text=True,timeout=300)
    if proc.returncode:
        raise ValueError(f'{member}: decode exit {proc.returncode}: {proc.stderr.strip()}')
    frames = [int(line.split('=',1)[1]) for line in proc.stdout.splitlines() if line.startswith('frame=')]
    if not frames or frames[-1] <= 0:
        raise ValueError(f'{member}: zero decoded frames')
    if not cached:
        partial.replace(target)
    return dict(video=target.name, compressed_bytes=packed, bytes=length, crc32=f'{crc:08x}',
                sha256=digest.hexdigest(), decoded_frames=frames[-1], seconds=round(monotonic()-t0,3),
                fetch_seconds=round(fetch_seconds,3), ranges=ranges, cached=cached)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('annotations',type=Path)
    parser.add_argument('--workers',type=int,default=10,choices=range(1,17))
    args=parser.parse_args()
    root=args.directory
    data=root/'data'
    cached_metadata=root/'central-directory.bin'
    directory=cached_metadata.read_bytes() if cached_metadata.exists() else read_range(*DIRECTORY)
    if hashlib.sha256(directory).hexdigest()!=DIR_SHA:
        raise ValueError('Official ZIP directory SHA-256 changed')
    cached_metadata.write_bytes(directory)
    split=zlib.decompress(read_range(9317,1013),-15)
    if hashlib.sha256(split).hexdigest()!=SPLIT_SHA:
        raise ValueError('Official test split SHA-256 changed')
    targets={'UCF_Crimes/Videos/'+line.strip().replace('\\','/') for line in split.decode().splitlines() if line.strip()}
    entries=select(directory, targets)
    raw=args.annotations.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ANNO_SHA:
        raise ValueError('Author annotations SHA-256 changed')
    annotations=json.loads(raw)
    by_file={PurePosixPath(row['video_path']).name:row for row in annotations}
    names={PurePosixPath(member).name for member in entries}
    if len(annotations)!=290 or len(names)!=290 or names!=by_file.keys():
        raise ValueError('Split does not contain exactly the 290 author video paths')
    if sum(bool(row['anomaly_span']) for row in annotations)!=140 or sum(len(row['anomaly_span']) for row in annotations)!=156:
        raise ValueError('Unexpected test label counts')
    (data/'other_datasets/ucf_test_anno.json').write_bytes(raw)
    targets={member:data/by_file[PurePosixPath(member).name]['video_path'] for member in entries}
    for target in targets.values():
        target.parent.mkdir(parents=True,exist_ok=True)
    need=sum(entry[1] for member,entry in entries.items() if not targets[member].exists())
    if shutil.disk_usage(root).free < need+2*1024**3:
        raise OSError('Insufficient space to finish staging')
    first=next(member for member in entries if PurePosixPath(member).name==FIRST)
    with (root/'download.jsonl').open('a',encoding='utf-8',buffering=1) as ledger:
        def report(row):
            data=json.dumps(row,allow_nan=False)
            print(data,flush=True)
            ledger.write(data+'\n')
        report(stage(first,entries[first],targets[first]))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(stage,member,entry,targets[member]):member
                  for member,entry in entries.items() if member!=first}
            failures=[]
            for future in as_completed(jobs):
                try:
                    report(future.result())
                except Exception as exc:
                    report(dict(video=targets[jobs[future]].name,error=str(exc)))
                    failures.append(exc)
                    if isinstance(exc,(ValueError,RuntimeError)):
                        for waiting in jobs:
                            waiting.cancel()
                        raise
            if failures:
                raise OSError(f'{len(failures)} bounded requests failed; rerun to reuse valid files')
    folder=data/'other_datasets/ucf_videos'
    if {p.name for p in folder.glob('*.mp4')} != names:
        raise ValueError('Unexpected final MP4 inventory')
    print('STAGING_OK 290',flush=True)


if __name__=='__main__':
    main()
