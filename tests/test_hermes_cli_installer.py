import io
import tarfile

import pytest

from integrations.hermes.install_openshell_cli import _find_binary


@pytest.mark.parametrize("compression", ["", ":gz", ":xz"])
def test_find_binary_reads_supported_tar_compressions(compression):
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode=f"w{compression}") as archive:
        binary = b"openshell cli"
        member = tarfile.TarInfo("usr/bin/openshell")
        member.size = len(binary)
        archive.addfile(member, io.BytesIO(binary))

    assert _find_binary(archive_bytes.getvalue()) == b"openshell cli"
