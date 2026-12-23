"""Extract only research and dependency sources from the pinned GitHub archive."""
import hashlib, json, zipfile
from pathlib import Path
base=Path("upstream")
tree=json.loads((base/"tree.json").read_bytes())
with zipfile.ZipFile(base/"code.zip") as z:
    prefix=z.namelist()[0]
    assert tree["sha"] in prefix
    for item in tree["tree"]:
        p=item["path"]
        if item["type"]!="blob" or not (p.endswith((".py",".toml",".lock",".yaml","seeds.txt")) or p in ("README.md","LICENSE")):
            continue
        dest=base/"code"/p
        assert dest.resolve().is_relative_to((base/"code").resolve())
        blob=z.read(prefix+p)
        assert hashlib.sha1(b"blob %d\0"%len(blob)+blob).hexdigest()==item["sha"]
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(blob)
print("Verified",tree["sha"])
