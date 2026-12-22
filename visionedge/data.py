"""Verified, local MNIST data loader; no torchvision dependency."""
import gzip
import hashlib
import io
import struct
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
import torch
from torch.utils.data import TensorDataset

BASE = Path(__file__).resolve().parents[1]
DEFAULT_DATA = BASE / "data" / "mnist"
MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MAX_COMPRESSED = 16 * 1024 * 1024
MAX_RAW = 48 * 1024 * 1024

def checksum(blob):
    return hashlib.md5(blob, usedforsecurity=False).hexdigest()

def prepare(root=DEFAULT_DATA):
    """Download data over verified TLS; validate against reference checksums."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    for name, expected in FILES.items():
        path = root / name
        if path.is_file() and path.stat().st_size <= MAX_COMPRESSED and checksum(path.read_bytes()) == expected:
            continue
        errors = []
        for mirror in MIRRORS:
            try:
                print(f"Downloading {name}", flush=True)
                with urlopen(Request(mirror + name, headers={"User-Agent": "VisionEdge/0.1"}), timeout=25) as response:
                    raw = response.read(MAX_COMPRESSED + 1)
                if len(raw) > MAX_COMPRESSED or checksum(raw) != expected:
                    raise ValueError("MNIST reference checksum mismatch")
                temp = path.with_suffix(".tmp")
                temp.write_bytes(raw)
                temp.replace(path)
                break
            except (OSError, ValueError) as e:
                errors.append(str(e))
        else:
            raise RuntimeError(f"Could not download verified {name}: {'; '.join(errors)}")
    return root

def _decode(blob, expected_magic, expected_count):
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        raw = stream.read(MAX_RAW+1)
    if len(raw) > MAX_RAW or len(raw) < 8:
        raise ValueError("Invalid IDX size")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != expected_magic or count != expected_count:
        raise ValueError("Unexpected IDX header")
    if magic == 2051:
        if len(raw) < 16 or struct.unpack(">II", raw[8:16]) != (28,28):
            raise ValueError("Expected 28 x 28 images")
        if len(raw) != 16 + count*784:
            raise ValueError("Invalid IDX image length")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).copy().reshape(count,28,28)
    if len(raw) != 8 + count:
        raise ValueError("Invalid IDX label length")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8).copy()
    if (labels > 9).any():
        raise ValueError("Unexpected digit label")
    return labels

def load_split(root=DEFAULT_DATA, train=True):
    prefix = "train" if train else "t10k"
    count = 60000 if train else 10000
    paths = [prefix+"-images-idx3-ubyte.gz", prefix+"-labels-idx1-ubyte.gz"]
    blobs = []
    for name in paths:
        p = Path(root)/name
        if not p.is_file() or p.stat().st_size > MAX_COMPRESSED:
            raise ValueError("MNIST not prepared or invalid. Run the prepare command.")
        blob = p.read_bytes()
        if checksum(blob) != FILES[name]:
            raise ValueError(f"Checksum mismatch for {name}; run prepare again.")
        blobs.append(blob)
    x = torch.from_numpy(_decode(blobs[0],2051,count)).unsqueeze(1).float().div_(255)
    y = torch.from_numpy(_decode(blobs[1],2049,count)).long()
    return TensorDataset(x,y)
