"""Extract pinned Microsoft x64 runtime DLLs for application-local deployment.

https://learn.microsoft.com/en-us/cpp/windows/deployment-in-visual-cpp
Uses bsdtar (included with macOS; libarchive-tools on Linux), never executes
the Windows installer, and retains its redistribution license.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

VERSION = "14.44.35211"
URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
SHA256 = "cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b"
REQUIRED = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def prepare(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "vc_redist.x64.exe"
    if not archive.is_file():
        partial = archive.with_suffix(".exe.part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(partial), URL], check=True)
        partial.replace(archive)
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(
            "VC runtime checksum mismatch; verify the Microsoft release before updating"
        )
    output = cache / f"vc-runtime-{VERSION}-x64"
    if all((output / name).is_file() for name in (*REQUIRED, "license.rtf", "source.json")):
        return output
    bsdtar = shutil.which("bsdtar")
    if bsdtar is None:
        raise RuntimeError("bsdtar is required to extract VC runtime (Linux: libarchive-tools)")

    def extract(cabinet: Path, member: str) -> bytes:
        return subprocess.check_output([bsdtar, "-xOf", str(cabinet), member])

    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        work = Path(temporary)
        cabinets = []
        start = 0
        while (offset := data.find(b"MSCF\0\0\0\0", start)) >= 0:
            start = offset + 8
            size = struct.unpack_from("<I", data, offset + 8)[0]
            if 36 <= size <= len(data) - offset:
                cabinet = work / f"container-{len(cabinets)}.cab"
                cabinet.write_bytes(data[offset : offset + size])
                cabinets.append(cabinet)
        if len(cabinets) != 2:
            raise ValueError("Unexpected VC installer cabinet layout")
        manifest = ET.fromstring(extract(cabinets[0], "0"))
        payloads = [element for element in manifest.iter() if element.tag.endswith("}Payload")]
        minimum = next(
            item for item in payloads
            if item.get("FilePath", "").endswith(r"vcRuntimeMinimum_amd64\cab1.cab")
        )
        inner = work / "minimum.cab"
        inner.write_bytes(extract(cabinets[1], minimum.attrib["SourcePath"]))
        members = subprocess.check_output([bsdtar, "-tf", str(inner)], text=True).splitlines()
        staged = work / "runtime"
        staged.mkdir()
        for member in members:
            if not member.endswith(".dll_amd64"):
                continue
            binary = extract(inner, member)
            pe_offset = struct.unpack_from("<I", binary, 0x3C)[0]
            if binary[pe_offset : pe_offset + 6] != b"PE\0\0\x64\x86":
                raise ValueError(f"Not an x64 PE binary: {member}")
            (staged / Path(member.removesuffix("_amd64")).name).write_bytes(binary)
        if not all((staged / name).is_file() for name in REQUIRED):
            raise ValueError("VC runtime DLLs are missing from the installer")
        license_payload = next(item for item in payloads if item.get("FilePath") == "license.rtf")
        (staged / "license.rtf").write_bytes(
            extract(cabinets[0], license_payload.attrib["SourcePath"])
        )
        (staged / "source.json").write_text(
            json.dumps({"version": VERSION, "url": URL, "sha256": SHA256}, indent=2) + "\n",
            encoding="utf-8",
        )
        output.mkdir(exist_ok=True)
        shutil.copytree(staged, output, dirs_exist_ok=True)
    return output


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]).resolve()))
