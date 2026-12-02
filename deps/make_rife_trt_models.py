# Makes the RIFE model for the TensorRT engine (plugin/rife/RifeTrt.cpp, "High engine" in Advanced) from the
# model OneEighty already ships: the ncnn files of RIFE v4.6 (flownet.param / flownet.bin from
# github.com/nihui/rife-ncnn-vulkan, MIT, itself converted from Practical-RIFE, MIT; fetched by setup_rife.bat).
# Nothing else goes in: the network is rebuilt layer by layer as ONNX with the same weights.
#
#   python make_rife_trt_models.py rife/rife-v4.6 tensorrt-rtx/models
#
# writes rife46_fields_fp32.onnx and rife46_fields_fp16.onnx (the one the plugin uses) into the second folder.
# Needs Python with numpy, onnx and onnxconverter-common.
#
# What changes against the ncnn model, around the unchanged network:
#   - inputs: "frames" [1, 6, H, W] (frame0 RGB then frame1 RGB, 0..1, any size) and "t" [1, 1, 1, 1] (the time,
#     a single number); the model pads the frames with zeros to a multiple of 32 (bottom / right) and spreads
#     the time over a plane itself, as the plugin's ncnn path does on the CPU;
#   - outputs: "flow" [1, Hp, Wp, 4] (f0x, f0y, f1x, f1y per pixel, in pixels; ncnn blob 327) and "mask"
#     [1, 1, Hp, Wp] (weight of frame0; blob 332), at the padded size. The network's own final warps are left
#     out: the plugin warps the full-resolution frames itself.
import os
import struct
import sys
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FLOW_BLOB, MASK_BLOB = "327", "332"
OPSET = 17


def read_param(path):
    with open(path, encoding="utf-8") as f:
        lines = [l.split() for l in f.read().splitlines() if l.strip()]
    assert lines[0] == ["7767517"], "not an ncnn param file"
    layers = []
    for tok in lines[2:]:
        kind, name, nin, nout = tok[0], tok[1], int(tok[2]), int(tok[3])
        ins, outs = tok[4:4 + nin], tok[4 + nin:4 + nin + nout]
        params = {}
        for kv in tok[4 + nin + nout:]:
            k, v = kv.split("=")
            k = int(k)
            if k <= -23300:  # an array: count, values...
                params[-k - 23300] = [float(x) for x in v.split(",")[1:]]
            else:
                params[k] = float(v) if ("." in v or "e" in v) else int(v)
        layers.append((kind, name, ins, outs, params))
    return layers


class Weights:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.d = f.read()
        self.o = 0

    def tagged(self, n):  # a weight blob with ncnn's 4-byte storage tag
        (flag,) = struct.unpack_from("<I", self.d, self.o)
        self.o += 4
        if flag == 0x01306B47:  # float16
            a = np.frombuffer(self.d, np.float16, n, self.o).astype(np.float32)
            self.o += (n * 2 + 3) // 4 * 4
        elif flag == 0:  # float32
            a = np.frombuffer(self.d, np.float32, n, self.o).copy()
            self.o += n * 4
        else:
            raise SystemExit("weight storage 0x%08X not handled" % flag)
        return a

    def raw(self, n):
        a = np.frombuffer(self.d, np.float32, n, self.o).copy()
        self.o += n * 4
        return a


def build(param_path, bin_path):
    layers = read_param(param_path)
    w = Weights(bin_path)
    nodes, inits = [], []
    alias = {}  # ncnn Split outputs -> their source

    def T(name):  # ONNX tensor name of an ncnn blob
        name = alias.get(name, name)
        return "b_" + name

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def node(op, ins, outs, name, **attrs):
        nodes.append(helper.make_node(op, ins, outs, name=name, **attrs))
        return outs[0]

    i64 = lambda *v: np.array(v, np.int64)
    f32 = lambda *v: np.array(v, np.float32)

    # ---- the part in front: pad the frames to a multiple of 32, split them, spread the time over a plane
    node("Shape", ["frames"], ["oe_shape"], "oe_shape")
    for ax, nm in ((2, "h"), (3, "w")):
        node("Gather", ["oe_shape", const("oe_i%d" % ax, i64(ax))], ["oe_" + nm], "oe_" + nm, axis=0)  # [1]
        node("Mod", ["oe_" + nm, const("oe_32" + nm, i64(32))], ["oe_m" + nm], "oe_m" + nm)
        node("Sub", [const("oe_32b" + nm, i64(32)), "oe_m" + nm], ["oe_s" + nm], "oe_s" + nm)
        node("Mod", ["oe_s" + nm, const("oe_32c" + nm, i64(32))], ["oe_p" + nm], "oe_p" + nm)  # padding, 0..31
    node("Concat", [const("oe_z6", i64(0, 0, 0, 0, 0, 0)), "oe_ph", "oe_pw"], ["oe_pads"], "oe_pads", axis=0)
    node("Pad", ["frames", "oe_pads", const("oe_zero", f32(0)[0])], ["oe_padded"], "oe_pad", mode="constant")
    node("Slice", ["oe_padded", const("oe_s0", i64(0)), const("oe_e3", i64(3)), const("oe_ax1", i64(1))], [T("in0")], "oe_in0")
    node("Slice", ["oe_padded", const("oe_s3", i64(3)), const("oe_e6", i64(6)), "oe_ax1"], [T("in1")], "oe_in1")
    node("Shape", ["oe_padded"], ["oe_pshape"], "oe_pshape")
    node("Gather", ["oe_pshape", const("oe_i23", i64(2, 3))], ["oe_hw"], "oe_hw", axis=0)
    node("Concat", [const("oe_11", i64(1, 1)), "oe_hw"], ["oe_tshape"], "oe_tshape", axis=0)
    node("Expand", ["t", "oe_tshape"], [T("in2")], "oe_in2")
    # ---- what the warps share: pixel coordinates and the scale to GridSample's -1..1 (align_corners)
    node("Gather", ["oe_pshape", const("oe_g2", i64(2))], ["oe_H"], "oe_H", axis=0)
    node("Gather", ["oe_pshape", const("oe_g3", i64(3))], ["oe_W"], "oe_W", axis=0)
    for nm, dim, shape in (("x", "oe_W", (1, 1, 1, -1)), ("y", "oe_H", (1, 1, -1, 1))):
        node("Squeeze", [dim, const("oe_sq" + nm, i64(0))], ["oe_n" + nm], "oe_n" + nm)
        node("Range", [const("oe_r0" + nm, np.array(0, np.int64)), "oe_n" + nm, const("oe_r1" + nm, np.array(1, np.int64))],
             ["oe_ri" + nm], "oe_ri" + nm)
        node("Cast", ["oe_ri" + nm], ["oe_rf" + nm], "oe_rf" + nm, to=TensorProto.FLOAT)
        node("Reshape", ["oe_rf" + nm, const("oe_rs" + nm, i64(*shape))], ["oe_c" + nm], "oe_c" + nm)  # 0..n-1
        node("Sub", [dim, const("oe_one" + nm, i64(1))], ["oe_d" + nm], "oe_d" + nm)
        node("Cast", ["oe_d" + nm], ["oe_df" + nm], "oe_df" + nm, to=TensorProto.FLOAT)
        node("Div", [const("oe_two" + nm, f32(2)), "oe_df" + nm], ["oe_k" + nm], "oe_k" + nm)  # 2 / (n - 1)

    def warp(name, image, flow, out):  # image(x + flow), bilinear, borders clamped
        g = []
        for nm, ch in (("x", 0), ("y", 1)):
            p = "%s_%s" % (name, nm)
            node("Slice", [flow, const(p + "_s", i64(ch)), const(p + "_e", i64(ch + 1)), "oe_ax1"], [p + "_f"], p + "_slice")
            node("Add", [p + "_f", "oe_c" + nm], [p + "_p"], p + "_add")
            node("Mul", [p + "_p", "oe_k" + nm], [p + "_n"], p + "_mul")
            g.append(node("Sub", [p + "_n", const(p + "_1", f32(1))], [p + "_g"], p + "_sub"))
        node("Concat", g, [name + "_grid_chw"], name + "_cat", axis=1)
        node("Transpose", [name + "_grid_chw"], [name + "_grid"], name + "_tr", perm=[0, 2, 3, 1])
        node("GridSample", [image, name + "_grid"], [out], name, mode="bilinear", padding_mode="border", align_corners=1)

    binary = {0: "Add", 1: "Sub", 2: "Mul", 3: "Div", 4: "Max", 5: "Min"}
    for kind, name, ins, outs, p in layers:
        if kind == "Input":
            continue  # in0 / in1 / in2 are made above
        if kind == "Split":
            for o in outs:
                alias[o] = alias.get(ins[0], ins[0])
            continue
        x = [T(i) for i in ins]
        y = T(outs[0])
        if kind in ("Convolution", "Deconvolution"):
            cout, k = p[0], p[1]
            stride, pad, dil = p.get(3, 1), p.get(4, 0), p.get(2, 1)
            wt = w.tagged(p[6])
            cin = p[6] // (cout * k * k)
            wt = wt.reshape(cout, cin, k, k)
            if kind == "Deconvolution":
                wt = np.ascontiguousarray(wt.transpose(1, 0, 2, 3))  # ncnn: out, in, kh, kw; ONNX: in, out, kh, kw
            names = [x[0], const(name + "_w", wt)]
            if p.get(5, 0):
                names.append(const(name + "_b", w.raw(cout)))
            act = p.get(9, 0)
            first = y if not act else name + "_pre"
            node("Conv" if kind == "Convolution" else "ConvTranspose", names, [first], name, kernel_shape=[k, k],
                 strides=[stride, stride], pads=[pad] * 4, dilations=[dil, dil])
            if act == 2:
                node("LeakyRelu", [first], [y], name + "_act", alpha=float(p[10][0]))
            elif act:
                raise SystemExit("activation %d not handled (%s)" % (act, name))
        elif kind == "ReLU":
            node("LeakyRelu", x, [y], name, alpha=float(p.get(0, 0.0)))
        elif kind == "Sigmoid":
            node("Sigmoid", x, [y], name)
        elif kind == "Concat":
            assert p.get(0, 0) == 0
            node("Concat", x, [y], name, axis=1)
        elif kind == "Interp":
            assert p.get(0) == 2 and not p.get(6, 0), "bilinear without align_corner expected"
            node("Resize", [x[0], "", const(name + "_scales", f32(1, 1, p[1], p[2]))], [y], name, mode="linear",
                 coordinate_transformation_mode="half_pixel")
        elif kind == "PixelShuffle":
            assert p.get(1, 0) == 0
            node("DepthToSpace", x, [y], name, blocksize=int(p[0]), mode="CRD")
        elif kind == "Crop":
            assert p[11] == [0.0], "channel crops expected"
            node("Slice", [x[0], const(name + "_s", i64(int(p[9][0]))), const(name + "_e", i64(int(p[10][0]))), "oe_ax1"],
                 [y], name)
        elif kind == "BinaryOp":
            op = p.get(0, 0)
            if p.get(1, 0):  # with a number
                c = const(name + "_c", f32(p[2]))
                if op == 7:  # b - x
                    node("Sub", [c, x[0]], [y], name)
                elif op == 8:  # b / x
                    node("Div", [c, x[0]], [y], name)
                else:
                    node(binary[op], [x[0], c], [y], name)
            else:
                node(binary[op], x, [y], name)
        elif kind == "Eltwise":
            assert p.get(0) == 1 and len(x) == 2, "weighted sum of two expected"
            c = p.get(1, [1.0, 1.0])
            a = node("Mul", [x[0], const(name + "_c0", f32(c[0]))], [name + "_a"], name + "_m0")
            b = node("Mul", [x[1], const(name + "_c1", f32(c[1]))], [name + "_b"], name + "_m1")
            node("Add", [a, b], [y], name)
        elif kind == "rife.Warp":
            warp(name, x[0], x[1], y)
        else:
            raise SystemExit("layer type %s not handled (%s)" % (kind, name))
    assert w.o == len(w.d), "weights left over: %d of %d bytes read" % (w.o, len(w.d))

    node("Transpose", [T(FLOW_BLOB)], ["flow"], "oe_flow", perm=[0, 2, 3, 1])
    node("Identity", [T(MASK_BLOB)], ["mask"], "oe_mask")
    # only what the two outputs need (the network's own final warps go)
    producer = {o: n for n in nodes for o in n.output}
    need, todo = set(), ["flow", "mask"]
    while todo:
        n = producer.get(todo.pop())
        if n is not None and id(n) not in need:
            need.add(id(n))
            todo.extend(i for i in n.input if i)
    kept = [n for n in nodes if id(n) in need]
    used = {i for n in kept for i in n.input}
    graph = helper.make_graph(
        kept, "rife46_fields",
        [helper.make_tensor_value_info("frames", TensorProto.FLOAT, [1, 6, "height", "width"]),
         helper.make_tensor_value_info("t", TensorProto.FLOAT, [1, 1, 1, 1])],
        [helper.make_tensor_value_info("flow", TensorProto.FLOAT, [1, "padded_height", "padded_width", 4]),
         helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, "padded_height", "padded_width"])],
        [i for i in inits if i.name in used])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="OneEighty")
    model.ir_version = 8
    onnx.checker.check_model(model)
    print("layers read: %d, ONNX nodes kept: %d of %d, warps kept: %d" %
          (len(layers), len(kept), len(nodes), sum(n.op_type == "GridSample" for n in kept)))
    return model


def to_fp16(model):
    # the network's arithmetic in 16-bit; inputs and outputs stay 32-bit
    from onnxconverter_common import float16
    warnings.filterwarnings("ignore")
    own_casts = {n.name for n in model.graph.node if n.op_type == "Cast"}
    m16 = float16.convert_float_to_float16(model, keep_io_types=True)
    # the converter leaves the model's own casts to float at 32-bit; TensorRT for RTX is strictly typed
    for n in m16.graph.node:
        if n.op_type == "Cast" and n.name in own_casts:
            for a in n.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    return m16


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    m = build(os.path.join(src, "flownet.param"), os.path.join(src, "flownet.bin"))
    onnx.save(m, os.path.join(dst, "rife46_fields_fp32.onnx"))
    onnx.save(to_fp16(m), os.path.join(dst, "rife46_fields_fp16.onnx"))
    # engines prebuilt from the old models (plugin/build.bat makes them) are stale now
    for name in os.listdir(dst):
        if name.endswith(".engine"):
            os.remove(os.path.join(dst, name))
    print("written to", dst)
