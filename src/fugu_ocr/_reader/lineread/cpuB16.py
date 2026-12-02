import os, sys, time, numpy as np, torch, torch.nn as nn


class TrunkG(nn.Module):
    def __init__(s, lm): super().__init__(); s.lm = lm
    def forward(s, x):
        a, c = s.lm.trunk_lite(x)
        fd = s.lm.find(a); return a, c, torch.sigmoid(fd[:, 0]), fd[:, 1:]

class HeadG(nn.Module):
    def __init__(s, lm): super().__init__(); s.lm = lm
    def forward(s, za, zc, T): return s.lm.head(za, zc, T)

def export(lm, out):
    os.makedirs(out, exist_ok=True); x = torch.rand(1, 1, 1024, 768)
    with torch.no_grad():
        torch.onnx.export(TrunkG(lm).eval(), (x,), f"{out}/trunk.onnx", input_names=["x"], output_names=["fa", "fc", "P", "Rg"], opset_version=17, dynamo=False,
                          dynamic_axes={"x": {2: "H", 3: "W"}, "fa": {2: "h4", 3: "w4"}, "fc": {2: "h16", 3: "w16"}, "P": {1: "h4", 2: "w4"}, "Rg": {2: "h4", 3: "w4"}})
        za, zc, T = torch.randn(3, lm.ea.in_channels, 50), torch.randn(3, lm.ec.in_channels, 50), torch.tensor([50, 20, 7])
        torch.onnx.export(HeadG(lm).eval(), (za, zc, T), f"{out}/head.onnx", input_names=["za", "zc", "T"], output_names=["lg"], opset_version=17, dynamo=False,
                          dynamic_axes={"za": {0: "n", 2: "t"}, "zc": {0: "n", 2: "t"}, "T": {0: "n"}, "lg": {0: "n", 1: "t"}})
    return f"{out}/trunk.onnx", f"{out}/head.onnx"

def export_cell(net, path):
    with torch.no_grad():
        torch.onnx.export(net.eval(), (torch.rand(2, 1, 512, 384),), path, input_names=["x"], output_names=["lg", "rg"], opset_version=17, dynamo=False,
                          dynamic_axes={"x": {0: "n", 2: "H", 3: "W"}, "lg": {0: "n", 2: "h", 3: "w"}, "rg": {0: "n", 2: "h", 3: "w"}})
    return path
