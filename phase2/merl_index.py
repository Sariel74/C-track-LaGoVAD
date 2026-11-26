from collections import Counter
import io
from pathlib import Path
import re
import ssl
from urllib.request import Request, urlopen
from zipfile import ZipFile
import certifi

URL = "https://zenodo.org/api/records/15707073/files/TestAndAnnotations.zip/content"
SIZE = 22077688246
CONTEXT = ssl.create_default_context(cafile=certifi.where())

class RangeZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise ValueError("Invalid offset")
        return self.pos

    def seekable(self):
        return True

    def read(self, count=-1):
        left = self.size - self.pos
        count = left if count < 0 else min(count, left)
        if count <= 0:
            return b""
        if count > 64 * 2**20:
            raise OSError("Request exceeds bounded read")
        chunks = []
        remaining = count
        while remaining:
            size = min(32 * 2**20, remaining)
            end = self.pos+size-1
            req = Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "Accept-Encoding": "identity"})
            with urlopen(req, context=CONTEXT, timeout=30) as resp:
                if (resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {self.pos}-{end}/{self.size}"
                        or resp.headers.get("Content-Encoding","identity") != "identity"):
                    raise OSError("Exact ZIP range unavailable")
                payload = resp.read(size + 1)
            if len(payload) != size:
                raise OSError("ZIP range length mismatch")
            self.pos += len(payload)
            remaining -= len(payload)
            chunks.append(payload)
        return b"".join(chunks)

if __name__ == "__main__":
    with ZipFile(RangeZip(URL,SIZE)) as archive:
        rows = archive.infolist()
        print("members",len(rows),Counter(Path(x.filename).suffix for x in rows),flush=True)
        print("sample",[(x.filename,x.file_size) for x in rows[:16]],flush=True)
        for m in rows:
            if Path(m.filename).name.lower() in ("readme.md","readme.txt"):
                print(archive.read(m).decode("utf-8-sig")[:9000])
        ann=[x for x in rows if Path(x.filename).suffix in (".txt",".csv",".json",".xml")]
        for m in ann[:3]:
            if m.file_size < 3_000_000:
                print(m.filename,archive.read(m).decode("utf-8-sig")[:1000])
