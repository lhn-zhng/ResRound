"""Stream an OCI image as a docker-load archive, preserving its config, layers and tag."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile


def convert(path, output):
    with tarfile.open(path) as src, tarfile.open(fileobj=output, mode="w|") as dst:
        def desc_path(desc):
            algorithm, digest = desc["digest"].split(":")
            return f"blobs/{algorithm}/{digest}"
        def read_json(name):
            return json.load(src.extractfile(name))
        index = read_json("index.json")
        manifest = read_json(desc_path(index["manifests"][0]))
        config = desc_path(manifest["config"])
        layers = [desc_path(desc) for desc in manifest["layers"]]
        info = tarfile.TarInfo("manifest.json")
        content = json.dumps([{"Config": config, "RepoTags": ["resround-910b:offline"],
                               "Layers": layers}]).encode()
        info.size = len(content)
        dst.addfile(info, io.BytesIO(content))
        for name in dict.fromkeys([config, *layers]):
            dst.addfile(src.getmember(name), src.extractfile(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    with subprocess.Popen(["docker", "load"], stdin=subprocess.PIPE) as load:
        with load.stdin as output:
            convert(parser.parse_args().archive, output)
        if load.wait():
            raise SystemExit(load.returncode)
