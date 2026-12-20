"""Temporary diagnosis: where does the MossFormer2 ONNX graph diverge from torch?"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from _parity import compare, describe
from onnx import TensorProto, helper

WINDOW = 32_000


def sin_cos_accuracy() -> None:
    x = (np.arange(4000, dtype=np.float32)[:, None] * np.float32(1.0)).astype(np.float32)
    x = np.concatenate([x, np.linspace(0, 4000, 100_000, dtype=np.float32)[:, None]])
    for op in ("Sin", "Cos"):
        g = helper.make_graph([helper.make_node(op, ["x"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 1])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 1])])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        got = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        ref64 = getattr(np, op.lower())(x.astype(np.float64))
        tch = getattr(torch, op.lower())(torch.from_numpy(x)).numpy()
        for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, 4001)):
            sel = (x >= lo) & (x < hi)
            print(f"  {op} |x| in [{lo},{hi}): ORT err vs fp64 max={np.abs(got - ref64)[sel].max():.2e}  "
                  f"torch err vs fp64 max={np.abs(tch - ref64)[sel].max():.2e}")


def main() -> None:
    original = torch.load
    torch.load = lambda *args, **kw: original(*args, **{**kw, "map_location": "cpu"})
    torch.nn.Module.cuda = lambda self, *args, **kw: self
    torch.Tensor.cuda = lambda self, *args, **kw: self
    from clearvoice import ClearVoice

    net = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"]).models[0].model.eval()
    from export_mossformer2ss import stable_group_norms
    print("replaced", stable_group_norms(net))
    import rotary_embedding_torch
    print("rotary_embedding_torch", getattr(rotary_embedding_torch, "__version__", "?"))
    mn = net.mask_net
    blocks = mn.mdl.intra_mdl.mossformerM
    taps_at = {"enc": net.enc, "pos_enc": mn.pos_enc, "conv1d_encoder": mn.conv1d_encoder,
               "flash0": blocks.layers[0], "fsmn0": blocks.fsmn[0], "flash1": blocks.layers[1],
               "flash11": blocks.layers[11], "flash23": blocks.layers[23], "mdl": mn.mdl,
               "mask_net": mn}
    flash0 = blocks.layers[0]
    taps: list = []
    fired: list = []
    taps_at.update({"to_qk0": flash0.to_qk, "to_hidden0": flash0.to_hidden, "to_out0": flash0.to_out})
    for name, mod in taps_at.items():
        def hook(m, i, o, name=name):
            taps.append(o)
            fired.append(name)
        mod.register_forward_hook(hook)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, mix):
            taps.clear()
            fired.clear()
            out = torch.stack(self.m(mix), dim=1)
            return (out, *taps)

    w = Wrap(net).eval()
    with torch.no_grad():
        w(torch.randn(1, WINDOW))
    names = list(fired)
    with tempfile.TemporaryDirectory() as d:
        for fold in (False,):
            path = str(Path(d) / f"m{fold}.onnx")
            torch.onnx.export(w, (torch.randn(1, WINDOW),), path, input_names=["mix"],
                              opset_version=17, do_constant_folding=fold, dynamo=False)
            mdl = onnx.load(path, load_external_data=False)
            ops = {}
            for n in mdl.graph.node:
                ops[n.op_type] = ops.get(n.op_type, 0) + 1
            print(f"do_constant_folding={fold}: Sin={ops.get('Sin', 0)} Cos={ops.get('Cos', 0)} "
                  f"Range={ops.get('Range', 0)} nodes={len(mdl.graph.node)}")
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            rng = np.random.default_rng(0)
            x = rng.standard_normal((1, WINDOW))
            x = (x / np.abs(x).max()).astype(np.float32)
            with torch.no_grad():
                ref = [t.numpy() for t in w(torch.from_numpy(x))]
            got = sess.run(None, {"mix": x})
            print(f"  output: {describe(compare(ref[0], got[0]))}")
            # hooks fire in call order; report in that order
            for i, (r, g) in enumerate(zip(ref[1:], got[1:])):
                print(f"  tap {names[i]}: shape {r.shape}: {describe(compare(r.reshape(-1, r.shape[-1]), g.reshape(-1, g.shape[-1])))}")
    sys.exit(0)


if __name__ == "__main__":
    main()
