"""Frozen FP32 convolution prepacking for the existing CPU Kokoro model.

No quantization, changed weights, alternate engine or resampling. A reversible
module-layout optimization using the installed PyTorch oneDNN implementation.
Validated against seeded native Kokoro output in latency_investigation artifacts.
"""


def prepack_convolutions(model):
    import torch
    from torch.utils.mkldnn import to_mkldnn

    if not torch.backends.mkldnn.is_available() or model.training:
        return 0, lambda: None
    changes = []
    try:
        for name, module in list(model.named_modules()):
            if not isinstance(module, torch.nn.Conv1d):
                continue
            parent_name, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            # Weight norm is frozen in inference. Compute its identical FP32
            # effective weight once before packing instead of every forward.
            if hasattr(module, "weight_g"):
                torch.nn.utils.remove_weight_norm(module)
            frozen = to_mkldnn(module)
            setattr(parent, leaf, frozen)
            changes.append((parent, leaf, module))
    except Exception:
        for parent, leaf, original in changes:
            setattr(parent, leaf, original)
        raise

    def restore():
        for parent, leaf, original in changes:
            setattr(parent, leaf, original)
    return len(changes), restore
