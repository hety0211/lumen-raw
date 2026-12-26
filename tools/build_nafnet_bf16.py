"""Build the Windows build's fixed-shape mixed BF16 NAFNet from the pinned FP32 model.

Only the build uses onnx, ml_dtypes and numpy. The runtime uses ONNX Runtime.
Use --reference to also write graphs with explicit ONNX BF16 casts at every
selected layer for numerical comparison. Never package the comparison graphs.
"""
import argparse
import hashlib
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
SHA = 'a455857d8490083b7ede87cd48ae5a56531a14701f7607565be9efd766e4664d'
DEEP = {'encoders.3', 'downs.3', 'middle_blks', 'ups.0', 'decoders.0'}


def bf16_input(nodes, x, prefix, direct_cast):
    """Return a BF16-rounded operand for FP32 convolution and accumulation."""
    def op(kind, suffix, *inputs, **attrs):
        result = prefix + suffix
        nodes.append(H.make_node(kind, inputs, [result], name=result, **attrs))
        return result

    if direct_cast:
        value = op('Cast', '_bf16', x, to=T.BFLOAT16)
        return op('Cast', '_float', value, to=T.FLOAT)
    # DirectML lacks a BF16 Cast. Copying each large feature map to the CPU
    # and back would interrupt the graph. Round in units of 2**(floor(log2
    # (abs(x))) - 7) on the GPU. ONNX Round uses nearest, ties to even.
    # Bound the zero case to avoid log(0) or subnormal steps on DirectML.
    size = op('Max', '_safe', op('Abs', '_abs', x), '_small')
    log2 = op('Mul', '_log2', op('Log', '_log', size), '_log2e')
    exponent = op('Sub', '_exponent', op('Floor', '_floor', log2), '_bits')
    step = op('Pow', '_step', '_two', exponent)
    units = op('Round', '_nearest', op('Div', '_units', x, step))
    return op('Mul', '_float', units, step)


def build(src, dest, side, reference=False):
    if side < 160 or side % 16:
        raise ValueError('Expected tile size divisible by 16')
    with src.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA:
            raise ValueError('Unexpected NAFNet graph or weights')
    model = onnx.load(src)
    g = model.graph
    conv_ids = [i for i, node in enumerate(g.node) if node.op_type == 'Conv']
    # Multiples of 16 always have zero alignment padding. Replace the dynamic
    # pad/slice scaffolding with the same output residual for the fixed input.
    core = list(g.node[conv_ids[0]:conv_ids[-1]+1])
    core[0].input[0] = g.input[0].name
    for spec in (g.input[0], g.output[0]):
        for dim, value in zip(spec.type.tensor_type.shape.dim, (1, 3, side, side)):
            dim.dim_value = value
    del g.value_info[:]
    if not reference:
        for k, v in [('_small', 2.0**-118), ('_log2e', 1/np.log(2.)), ('_bits', 7.), ('_two', 2.)]:
            g.initializer.append(nh.from_array(np.array(v, np.float32), k))
    params = {w.name: w for w in g.initializer}
    nodes = []
    count = total = 0
    for i, node in enumerate(core):
        layer = node.name.split('/')[1]
        if node.op_type == 'Conv' and layer in DEEP:
            name = node.input[1]
            weight = params[name]
            values = nh.to_array(weight).astype(ml_dtypes.bfloat16)
            if not np.isfinite(values).all():
                raise ValueError(name)
            weight.CopyFrom(nh.from_array(values, name + '.bf16'))
            nodes.append(H.make_node('Cast', [weight.name], [name], name='expand_' + name, to=T.FLOAT))
            # Explicit BF16 storage for channel-attention vectors and for
            # activations at the bottleneck boundaries. Keep biases, norms,
            # skip connections, high-resolution detail layers and I/O FP32.
            direct = reference or '/sca/' in node.name or layer in {'downs.3', 'ups.0'}
            node.input[0] = bf16_input(nodes, node.input[0], f'activation_{i}', direct)
            count += 1
            total += values.size
        nodes.append(node)
    if (count, total) != (134, 27812864):
        raise ValueError('Unexpected NAFNet structure')
    nodes.append(H.make_node('Add', [core[-1].output[0], g.input[0].name], [g.output[0].name], name='residual'))
    del g.node[:]
    g.node.extend(nodes)
    H.set_model_props(model, {'precision': 'BF16 operands, FP32 compute',
                              'activation_rounding': 'cast' if reference else 'cast and nearest-even',
                              'source_sha256': SHA})
    onnx.checker.check_model(model, full_check=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    onnx.save(model, dest)
    print(dest.name, count, total, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    source = ROOT / 'assets/models/nafnet-sidd.onnx'
    for edge in (320, 512):
        name = f'nafnet-bf16-{edge}.onnx'
        build(source, ROOT / 'assets/denoise' / name, edge)
        if args.reference:
            build(source, args.reference / name, edge, True)
