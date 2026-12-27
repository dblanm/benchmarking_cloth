"""Fetch only the point clouds of some sequences of the benchmark dataset.

The dataset is one 3.8 GB zip on Zenodo (record 13823986). This reads the zip
index with HTTP range requests and downloads the "cloud" folders that are asked
for, so a single sequence costs a few tens of MB.
"""

import argparse
import io
import os
import shutil
import time
import zipfile

import requests

URL = "https://zenodo.org/api/records/13823986/files/Benchmarking_cloth.zip/content"


class HttpFile(io.RawIOBase):
    """Read-only, seekable view of a remote file."""

    def __init__(self, url, block=16 * 1024 * 1024):
        self.url = url
        self.block = block
        self.pos = 0
        self.start = 0
        self.cache = b""
        self.session = requests.Session()
        self.size = int(self._get(0, 0).headers["Content-Range"].split("/")[1])

    def _get(self, first, last):
        for attempt in range(6):
            try:
                answer = self.session.get(
                    self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=120
                )
                if answer.status_code == 206:
                    return answer
                if answer.status_code < 500:
                    answer.raise_for_status()
                    raise RuntimeError("the server ignored the range request")
            except (requests.ConnectionError, requests.Timeout):
                pass
            time.sleep(5 * (attempt + 1))  # busy server: wait and ask again
        raise RuntimeError(f"no answer from {self.url}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        if not self.start <= self.pos < self.start + len(self.cache):
            last = min(self.pos + self.block, self.size) - 1
            self.start = self.pos
            self.cache = self._get(self.pos, last).content
        begin = self.pos - self.start
        part = self.cache[begin : begin + len(buffer)]
        buffer[: len(part)] = part
        self.pos += len(part)
        return len(part)


def fetch(sequences, out_dir, url=URL):
    """Download <cloth>/<task>/cloud for each (cloth, task) into out_dir."""
    with zipfile.ZipFile(io.BufferedReader(HttpFile(url))) as archive:
        for cloth, task in sequences:
            key = f"{cloth}/{task}/cloud/"
            members = [
                m for m in archive.infolist() if key in m.filename and not m.is_dir()
            ]
            if not members:
                raise RuntimeError(f"{key} is not in the archive")
            target = os.path.join(out_dir, cloth, task, "cloud")
            os.makedirs(target, exist_ok=True)
            members.sort(key=lambda m: m.header_offset)
            for member in members:
                path = os.path.join(target, os.path.basename(member.filename))
                if os.path.exists(path) and os.path.getsize(path) == member.file_size:
                    continue
                with archive.open(member) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            size = sum(m.compress_size for m in members) / 1e6
            print(f"[fetch] {cloth}/{task}: {len(members)} clouds, {size:.0f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir")
    parser.add_argument("--cloth", default="chequered_rag_0")
    parser.add_argument("--task", default="dynamic")
    args = parser.parse_args()
    fetch([(args.cloth, args.task)], args.out_dir)
