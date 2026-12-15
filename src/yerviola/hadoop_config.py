"""HDFS config generator for storage host"""
import argparse
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

def xml_config(properties: dict[str, str]) -> bytes:
    config = ET.Element("configuration")
    for k, v in properties.items():
        entry = ET.SubElement(config, "property")
        ET.SubElement(entry, "name").text = k
        ET.SubElement(entry, "value").text = v 
    ET.indent(config, space="  ")
    return ET.tostring(config, encoding="utf-8", xml_declaration=True) + b"\n"


def generate_config(*, name_node: str, namespace: Path,blocks: Path, replication: int,block_size_mib: int, retained_disk_mib: int, output: Path) -> None:
    uri = urlsplit(name_node)
    if (uri.scheme != "hdfs" or not uri.hostname or not uri.port or uri.username or uri.password or uri.query or uri.fragment or uri.path not in {"", "/"} or any(char.isspace() for char in uri.netloc)): raise ValueError("Use NameNode URI such as hdfs://storage:8020")
    if not namespace.is_absolute() or not blocks.is_absolute(): raise ValueError("NameNode and DataNode paths have to be absolute")
    namespace, blocks = namespace.resolve(), blocks.resolve()
    if namespace.is_relative_to(blocks) or blocks.is_relative_to(namespace): raise ValueError("NameNode and DataNode dirs have to be disjoint")
    if replication < 1 or block_size_mib < 1 or retained_disk_mib < 0: raise ValueError("Replication and block sizes must be > 0 and the disk reserve >= 0 ")
    output.mkdir(parents=True, exist_ok=True)
    for fname, cfg in (
        ("core-site.xml", {"fs.defaultFS": f"hdfs://{uri.netloc}"}), # Connectivity xml
        ("hdfs-site.xml", {   # HDFS config xml
            "dfs.namenode.name.dir": namespace.as_uri(),
            "dfs.datanode.data.dir": blocks.as_uri(),
            "dfs.replication": str(replication),
            "dfs.blocksize": str(block_size_mib * 1024 * 1024),
            "dfs.datanode.du.reserved": str(retained_disk_mib * 1024 * 1024),
        })):
        (output / fname).write_bytes(xml_config(cfg))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name-node", required=True)
    parser.add_argument("--namespace", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replication", type=int, default=1)
    parser.add_argument("--block-size-mib", type=int, default=128)
    parser.add_argument("--retained-disk-mib", type=int, required=True)
    try:
        generate_config(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"HDFS configuration: {exc}\n")
