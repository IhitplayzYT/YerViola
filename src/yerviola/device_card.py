"""Deterministic Device Card capability assertions"""
from typing import Literal

CardCapability = Literal["native_cpu", "workspace_storage", "hdfs_client", "spark_submit", "nvidia_gpu", "systemd"]
CARD_CAPABILITY_NAMES: tuple[str, ...] = ("native_cpu", "workspace_storage", "hdfs_client", "spark_submit", "nvidia_gpu", "systemd")

def derive_card_capabilities(facts: dict) -> list[str]:
    capabilities = ["native_cpu"]
    workspace = facts.get("workspace")
    # Device has storage capabilities
    if isinstance(workspace, dict) and type(workspace.get("capacity_bytes")) is int and workspace["capacity_bytes"] > 0: capabilities.append("workspace_storage")
    runtimes = facts.get("runtime_candidates")
    if isinstance(runtimes, list):
        # Hadoop HDFS and MapReduce
        if "hdfs" in runtimes or "hadoop" in runtimes: capabilities.append("hdfs_client")
        # Spark dataprocessing
        if "spark-submit" in runtimes: capabilities.append("spark_submit")
    accelerators = facts.get("accelerators")
    # 10de is vendor id for nvidia based cards 
    nvidia_pci = isinstance(accelerators, list) and any(isinstance(item, dict) and item.get("vendor_id") == "10de" for item in accelerators)
    models = facts.get("nvidia_models")
    # System has Nvidia Compute
    if nvidia_pci or (isinstance(models, list) and bool(models)): capabilities.append("nvidia_gpu")
    facilities = facts.get("facilities")
    # Systemd for scheduling services and autostart routines
    if isinstance(facilities, dict) and facilities.get("systemd_running") is True: capabilities.append("systemd")
    return capabilities
