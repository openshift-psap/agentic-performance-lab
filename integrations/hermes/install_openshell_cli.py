"""Install the pinned Linux OpenShell CLI into a shared writable volume."""

from __future__ import annotations

import io
import tarfile
import urllib.request
from pathlib import Path

VERSION = "0.1.8"
ARCHITECTURE = "amd64"
INSTALL_DIRECTORY = Path("/opt/openshell/bin")
PACKAGE_PATH = Path("/tmp/openshell.deb")


def _package_data() -> bytes:
    with PACKAGE_PATH.open("rb") as package:
        if package.read(8) != b"!<arch>\n":
            raise RuntimeError("downloaded OpenShell package is not a Debian archive")
        while True:
            header = package.read(60)
            if len(header) < 60:
                break
            name = header[0:16].decode("ascii").strip()
            member_size = int(header[48:58].decode("ascii").strip())
            payload = package.read(member_size)
            if member_size % 2:
                package.read(1)
            if "data.tar" in name:
                return payload
    raise RuntimeError("OpenShell package has no data archive")


def _find_binary(package_data: bytes) -> bytes:
    try:
        archive = tarfile.open(fileobj=io.BytesIO(package_data), mode="r:*")
    except tarfile.TarError as exc:
        raise RuntimeError("OpenShell Debian package contains an unreadable data archive") from exc

    for member in archive.getmembers():
        if not member.isfile() or not (
            member.name.endswith("usr/bin/openshell")
            or member.name.endswith("/openshell")
        ):
            continue
        source = archive.extractfile(member)
        if source is None:
            break
        return source.read()
    raise RuntimeError("OpenShell binary was missing from the release package")


def main() -> int:
    download_url = (
        f"https://github.com/NVIDIA/OpenShell/releases/download/v{VERSION}/"
        f"openshell_{VERSION}-1_{ARCHITECTURE}.deb"
    )
    urllib.request.urlretrieve(download_url, PACKAGE_PATH)
    INSTALL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    executable = INSTALL_DIRECTORY / "openshell"
    executable.write_bytes(_find_binary(_package_data()))
    executable.chmod(0o755)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
