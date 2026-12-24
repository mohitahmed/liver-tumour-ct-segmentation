"""Download and extract MSD Task03_Liver (29 GB). Resumable; verified against the S3 checksum."""
import hashlib
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://msd-for-monai-eu.s3.amazonaws.com/Task03_Liver.tar"
SIZE, ETAG = 28925891584, "288b95e0d9ead5215f43f2aa9d786f2e-3449"
PART = 8 * 2**20  # the object was uploaded in 8 MiB parts, so the ETag is md5(md5(part)...)
RAW = Path("data/raw")
TAR, STATE = RAW / "Task03_Liver.tar", RAW / "parts.txt"
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 24


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    n = -(-SIZE // PART)
    if not TAR.exists():
        TAR.touch()
    with open(TAR, "r+b") as f:
        f.truncate(SIZE)
    done = dict(l.split() for l in STATE.read_text().splitlines()) if STATE.exists() else {}
    done = {int(k): v for k, v in done.items()}
    todo = [i for i in range(n) if i not in done]
    lock, start, count = threading.Lock(), time.time(), 0

    def fetch(i):
        nonlocal count
        a, b = i * PART, min((i + 1) * PART, SIZE)
        for attempt in range(20):
            try:
                req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) == b - a:
                    break
            except OSError:
                pass
            time.sleep(min(30, 2**attempt))
        else:
            raise RuntimeError(f"part {i} failed")
        with lock:
            with open(TAR, "r+b") as f:
                f.seek(a)
                f.write(data)
            done[i] = hashlib.md5(data).hexdigest()
            with open(STATE, "a") as f:
                f.write(f"{i} {done[i]}\n")
            count += 1
            if count % 50 == 0:
                rate = count * PART / (time.time() - start) / 1e6
                print(f"{len(done)}/{n} parts, {rate:.1f} MB/s, "
                      f"{(n - len(done)) * PART / rate / 6e7:.0f} min left", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fetch, todo))
    digest = hashlib.md5(b"".join(bytes.fromhex(done[i]) for i in range(n))).hexdigest()
    assert f"{digest}-{n}" == ETAG, "checksum mismatch: delete data/raw and retry"
    print("checksum ok; extracting labelled volumes", flush=True)
    with tarfile.open(TAR) as tar:
        for m in tar:
            name = Path(m.name)
            if m.isfile() and not name.name.startswith("._") and name.parent.name in ("imagesTr", "labelsTr"):
                tar.extract(m, RAW, filter="data")
    print("done", flush=True)


if __name__ == "__main__":
    main()
