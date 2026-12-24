"""Run native operation inside a deadline supervised child """

import json
import math
import sys
from pydantic import ValidationError

from .domain import ExecutionMetrics, OPERATIONS, json_nesting_exceeds, load_operations

def run(request: dict) -> dict:
    load_operations()
    op = request.get("operation")
    impl = OPERATIONS.get(op) if isinstance(op, str) else None
    if impl is None: return {"error": "Operation is not installed/found", "failure_kind": "capability"}
    inputs = request.get("inputs", [])
    if not isinstance(inputs, list) or len(inputs) > 16: return {"error": "Task inputs are invalid", "failure_kind": "permanent"}
    try:
        encoded = json.dumps(inputs, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode()) > 65_536 or json_nesting_exceeds(inputs): return {"error": "Task inputs exceeds size or nesting limit", "failure_kind": "permanent"}
    except (TypeError, ValueError, OverflowError, RecursionError): return {"error": "Task inputs are invalid", "failure_kind": "permanent"}
    req_params = request.get("parameters")
    if not isinstance(req_params, dict): return {"error": "Operation parameters are invalid", "failure_kind": "permanent"}
    if "inputs" in req_params: return {"error": "Operation parameters can't override resolved inputs", "failure_kind": "permanent"}
    if inputs and "inputs" not in impl.parameters.model_fields: return {"error": "Operation does not accept task inputs", "failure_kind": "permanent"}
    req_params = dict(req_params)
    if "inputs" in impl.parameters.model_fields: req_params["inputs"] = inputs
    try: params = impl.parameters.model_validate(req_params)
    except ValidationError: return {"error": "Operation parameters are invalid", "failure_kind": "permanent"}
    try: value = impl.compute(params)
    except ImportError: return {"error": "Native Operation runtime is unavailable", "failure_kind": "capability"}
    except OverflowError: return {"error": "Operation exceeded the finite numeric range", "failure_kind": "permanent"}
    except Exception as error:
        if type(error).__name__ in {"OutOfMemoryError", "CudaOutOfMemoryError"} and type(error).__module__.startswith("torch"): return {"error": "CUDA memory limit was exceeded", "failure_kind": "gpu_oom"}
        return {"error": "Operation failed", "failure_kind": "transient"}
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try: finite_value = math.isfinite(value)
        except OverflowError: finite_value = False
        if not finite_value: return {"error": "Operation returned a non finite scalar", "failure_kind": "permanent"}
        try: normalized_value = float(value)
        except OverflowError: return {"error": "Operation returned a non finite scalar", "failure_kind": "permanent"}
        return {"value": normalized_value}
    if value is None: return {"error": "Operation returned null", "failure_kind": "permanent"}
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode()) > 65_536: return {"error": "Operation output exceeds 64 KiB", "failure_kind": "permanent"}
        normalized = json.loads(encoded)
        if json_nesting_exceeds(normalized): return {"error": "Operation output exceeds 64 nesting levels", "failure_kind": "permanent"}
    except (TypeError, ValueError, OverflowError, RecursionError): return {"error": "Operation returned a non JSON value", "failure_kind": "permanent"}
    result = {"output": normalized}
    if isinstance(normalized, dict) and "__yerviola_execution_metrics__" in normalized:
        metrics = normalized.pop("__yerviola_execution_metrics__")
        if not isinstance(metrics, dict): return {"error": "Operation metrics are invalid", "failure_kind": "permanent"}
        try: result["execution_metrics"] = ExecutionMetrics.model_validate(metrics).model_dump(mode="json", exclude_none=True)
        except (TypeError, ValueError, OverflowError, ValidationError): return {"error": "Operation metrics are invalid", "failure_kind": "permanent"}
        result["output"] = normalized
    return result

def main() -> None:
    request = json.loads(sys.stdin.read(1_000_001))
    if not isinstance(request, dict) or len(json.dumps(request).encode()) > 1_000_000: raise ValueError("Native request is not a bounded JSON object")
    print(json.dumps(run(request), allow_nan=False))

if __name__ == "__main__": main()