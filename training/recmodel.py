"""Indra's rec_rtl recognizer rebuilt as a trainable PyTorch model.
The architecture was read from rec_rtl.onnx (indra-ocr weights v1.2.0): a 32x4 stride stem,
10 masked depthwise-separable 1-D blocks with squeeze-excite, and a CTC head over 1,355 tokens
(+ blank). Weights are loaded straight from the ONNX file, so nothing is retrained from zero."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, c=128, e=256, s=64):
        super().__init__()
        self.dw = nn.Conv1d(c, c, 9, padding=4, groups=c)      # BatchNorm is folded into this conv
        self.expand = nn.Conv1d(c, e, 1)
        self.fc1 = nn.Conv1d(e, s, 1)
        self.fc2 = nn.Conv1d(s, e, 1)
        self.project = nn.Conv1d(e, c, 1)

    def forward(self, x, mask, denom):
        h = F.hardswish(self.expand(self.dw(x)))
        se = (h * mask).sum(2, keepdim=True) / denom          # mean over the real (unpadded) timesteps
        h = h * torch.sigmoid(self.fc2(F.relu(self.fc1(se))))
        return (x + self.project(h)) * mask


class RecRTL(nn.Module):
    def __init__(self, n_classes=1356, blocks=10):
        super().__init__()
        self.stem = nn.Conv2d(1, 128, (32, 4), stride=(32, 4))
        self.stem_bn = nn.BatchNorm1d(128)
        self.blocks = nn.ModuleList(Block() for _ in range(blocks))
        self.head = nn.Conv1d(128, n_classes, 1)

    def lengths(self, widths, T):
        return torch.clamp(torch.div(widths + 3, 4, rounding_mode='floor'), max=T)

    def forward(self, x, widths):
        h = self.stem(x[:, :, :32]).squeeze(2)                 # [B, 128, T]
        T = h.shape[2]
        lengths = self.lengths(widths, T)
        mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).float()[:, None, :]
        denom = mask.sum(2, keepdim=True).clamp(min=1.0)
        h = F.hardswish(self.stem_bn(h)) * mask
        for b in self.blocks:
            h = b(h, mask, denom)
        return self.head(h).transpose(1, 2), lengths            # logits [B, T, C], lengths [B]


class Exportable(nn.Module):
    """Same inputs and outputs as Indra's rec_rtl.onnx: x, widths -> ids, lengths, logits."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x, widths):
        logits, lengths = self.m(x, widths)
        return logits.argmax(-1), lengths, logits


def load_from_onnx(path):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(path).graph
    W = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in g.initializer}
    if 'rec.head.bias' not in W:                        # a model exported by this kit (names 'm.*')
        sd = {k[2:]: v for k, v in W.items() if k.startswith('m.')}
        m = RecRTL(n_classes=sd['head.bias'].shape[0])
        m.load_state_dict(sd, strict=True)
        return m.eval()
    m = RecRTL(n_classes=W['rec.head.bias'].shape[0])
    sd = {'stem.weight': W['rec.stem.weight'], 'stem.bias': W['rec.stem.bias'],
          'stem_bn.weight': W['rec.stem_bn.weight'], 'stem_bn.bias': W['rec.stem_bn.bias'],
          'stem_bn.running_mean': W['rec.stem_bn.running_mean'], 'stem_bn.running_var': W['rec.stem_bn.running_var'],
          'head.weight': W['rec.head.weight'], 'head.bias': W['rec.head.bias']}
    # depthwise convs carry exported (folded) names; take them in graph order
    dw = [n for n in g.node if n.op_type == 'Conv' and any(a.name == 'group' and a.i == 128 for a in n.attribute)]
    assert len(dw) == len(m.blocks)
    for i, n in enumerate(dw):
        sd['blocks.%d.dw.weight' % i] = W[n.input[1]]; sd['blocks.%d.dw.bias' % i] = W[n.input[2]]
        for k in ('expand', 'project'):
            sd['blocks.%d.%s.weight' % (i, k)] = W['rec.blocks.%d.%s.weight' % (i, k)]
            sd['blocks.%d.%s.bias' % (i, k)] = W['rec.blocks.%d.%s.bias' % (i, k)]
        for k in ('fc1', 'fc2'):
            sd['blocks.%d.%s.weight' % (i, k)] = W['rec.blocks.%d.se.%s.weight' % (i, k)]
            sd['blocks.%d.%s.bias' % (i, k)] = W['rec.blocks.%d.se.%s.bias' % (i, k)]
    m.load_state_dict(sd, strict=True)
    return m.eval()


def export_onnx(m, path):
    m.eval()
    x = torch.zeros(2, 1, 32, 256); w = torch.tensor([256, 200])
    kw = dict(input_names=['x', 'widths'], output_names=['ids', 'lengths', 'logits'], opset_version=17,
              dynamic_axes={'x': {0: 'B', 3: 'W'}, 'widths': {0: 'B'}, 'ids': {0: 'B', 1: 'T'},
                            'lengths': {0: 'B'}, 'logits': {0: 'B', 1: 'T'}})
    try:
        torch.onnx.export(Exportable(m), (x, w), path, dynamo=False, **kw)
    except TypeError:                                   # older torch has no dynamo argument
        torch.onnx.export(Exportable(m), (x, w), path, **kw)
