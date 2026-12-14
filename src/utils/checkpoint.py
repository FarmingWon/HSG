import re
import socket
from pathlib import Path
from typing import Any, Dict

import torch

CODE_VERSION = "anonymous_release_1"

_PATH_PATTERN = re.compile(r"/home/[^/\s\"']+|/Users/[^/\s\"']+|C:\\\\Users\\\\[^\\\\\s\"']+")


def _scrub_check(obj: Any) -> None:
    hostname = socket.gethostname()
    if isinstance(obj, str):
        if _PATH_PATTERN.search(obj) or (hostname and hostname in obj):
            raise ValueError(f"Anonymity scrub failed: checkpoint value contains a path/hostname: {obj!r}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _scrub_check(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _scrub_check(v)


def save_inference_checkpoint(
    path: str,
    model: torch.nn.Module,
    standardizer_state: Dict,
    config: Dict[str, Any],
    extra: Dict[str, Any] = None,
) -> None:
    payload = {
        "encoder_state_dict": model.state_dict(),
        "standardizer_state": standardizer_state,
        "config": dict(config),
        "code_version": CODE_VERSION,
    }
    if extra:
        payload["extra"] = extra
    _scrub_check(payload)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_inference_checkpoint(path: str) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "code_version" not in payload:
        raise ValueError(f"Checkpoint {path} is missing code_version -- not produced by this package.")
    return payload
