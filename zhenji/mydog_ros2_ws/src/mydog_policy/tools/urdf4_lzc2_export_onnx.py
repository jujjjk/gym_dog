# Copyright (c) 2026-2027 zh
"""
内容：
    将已确认的 URDF4 TorchScript 导出为标准 ONNX 运算，并写入模型合同。

用法：
    python tools/urdf4_lzc2_export_onnx.py --torchscript resource/urdf4_lzc2/student.pt \
        --contract resource/urdf4_lzc2/model_contract.json --output resource/urdf4_lzc2/student.onnx
"""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import Tuple

import onnx
from onnx import helper
import torch
from torch import Tensor
from torch.onnx.symbolic_helper import parse_args

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mydog_policy.urdf4_lzc2_onnx import INPUT, OPSET, OUTPUT, PROVIDER


@parse_args("v", "i")
def diag(g, x, diagonal):
    if diagonal != 0:
        raise ValueError("URDF4 prior requires a main diagonal")
    identity = g.op("Constant", value_t=torch.eye(4, dtype=torch.float32))
    return g.op("Mul", x, identity)


@parse_args("v", "v", "b")
def solve(g, a, b, left):
    """对先验的四维正定加权最小二乘执行消元与回代。"""
    if not left:
        raise ValueError("URDF4 prior requires a left solve")
    index = [g.op("Constant", value_t=torch.tensor([i], dtype=torch.int64)) for i in range(4)]
    matrix = [g.op("Gather", a, k, axis_i=1) for k in index]
    rhs = [g.op("Gather", b, k, axis_i=1) for k in index]
    for i in range(3):
        pivot = g.op("Gather", matrix[i], index[i], axis_i=2)
        for j in range(i + 1, 4):
            factor = g.op("Div", g.op("Gather", matrix[j], index[i], axis_i=2), pivot)
            matrix[j] = g.op("Sub", matrix[j], g.op("Mul", factor, matrix[i]))
            rhs[j] = g.op("Sub", rhs[j], g.op("Mul", factor, rhs[i]))
    solution = list(rhs)
    for i in reversed(range(4)):
        remain = rhs[i]
        for j in range(i + 1, 4):
            coefficient = g.op("Gather", matrix[i], index[j], axis_i=2)
            remain = g.op("Sub", remain, g.op("Mul", coefficient, solution[j]))
        solution[i] = g.op("Div", remain, g.op("Gather", matrix[i], index[i], axis_i=2))
    return g.op("Concat", *solution, axis_i=1)


def atan2(g, y, x):
    """保留 PyTorch 转角定义，包括坐标轴和带符号的零。"""
    zero = g.op("Constant", value_t=torch.tensor(0., dtype=torch.float32))
    one = g.op("Constant", value_t=torch.tensor(1., dtype=torch.float32))
    pi = g.op("Constant", value_t=torch.tensor(math.pi, dtype=torch.float32))
    half_pi = g.op("Constant", value_t=torch.tensor(math.pi / 2., dtype=torch.float32))
    x_zero, y_zero = g.op("Equal", x, zero), g.op("Equal", y, zero)
    x_negative = g.op("Less", g.op("Reciprocal", x), zero)
    y_negative = g.op("Less", g.op("Reciprocal", y), zero)
    signed_pi = g.op("Where", y_negative, g.op("Neg", pi), pi)
    signed_half_pi = g.op("Where", y_negative, g.op("Neg", half_pi), half_pi)
    angle = g.op("Atan", g.op("Div", y, g.op("Where", x_zero, one, x)))
    quadrant = g.op("Where", x_negative, g.op("Add", angle, signed_pi), angle)
    zero_axis = g.op("Where", y_zero, g.op("Where", x_negative, signed_pi, y), signed_half_pi)
    return g.op("Where", x_zero, zero_axis, quadrant)


@torch.jit.script
def put(queue: Tensor, pos: int, value: Tensor) -> Tensor:
    return queue.scatter(0, torch.tensor([pos]), value.reshape(1))

@torch.jit.script
def swap(queue: Tensor, first: int, second: int) -> Tensor:
    locations = torch.tensor([first, second])
    return queue.scatter(0, locations, queue.index_select(0, locations.flip(0)))


@torch.jit.script
def adjust_heap(queue: Tensor, scores: Tensor, first: int, hole: int, length: int, value: Tensor) -> Tensor:
    top, child = hole, hole
    while child < (length - 1) // 2:
        child = 2 * (child + 1)
        if bool(scores[queue[first + child]] < scores[queue[first + child - 1]]):
            child -= 1
        queue = put(queue, first + hole, queue[first + child])
        hole = child
    if length % 2 == 0 and child == (length - 2) // 2:
        child = 2 * (child + 1) - 1
        queue = put(queue, first + hole, queue[first + child])
        hole = child
    while hole > top and bool(scores[queue[first + (hole - 1) // 2]] < scores[value]):
        parent = (hole - 1) // 2
        queue = put(queue, first + hole, queue[first + parent])
        hole = parent
    return put(queue, first + hole, value)


@torch.jit.script
def insertion(queue: Tensor, scores: Tensor, first: int, last: int) -> Tensor:
    for i in range(first + 1, last):
        item = queue[i]
        j = i
        while j > first and bool(scores[item] < scores[queue[j - 1]]):
            queue = put(queue, j, queue[j - 1])
            j -= 1
        queue = put(queue, j, item)
    return queue


@torch.jit.script
def partition(queue: Tensor, scores: Tensor, first: int, last: int) -> Tuple[Tensor, int]:
    a, b, c = first + 1, (first + last) // 2, last - 1
    x, y, z = scores[queue[a]], scores[queue[b]], scores[queue[c]]
    if bool(x < y):
        if bool(y < z):
            median = b
        elif bool(x < z):
            median = c
        else:
            median = a
    elif bool(x < z):
        median = a
    elif bool(y < z):
        median = c
    else:
        median = b
    queue = swap(queue, first, median)
    pivot = scores[queue[first]]
    i, j = first + 1, last
    active = True
    while active:
        while bool(scores[queue[i]] < pivot):
            i += 1
        j -= 1
        while bool(pivot < scores[queue[j]]):
            j -= 1
        active = i < j
        if active:
            queue = swap(queue, i, j)
            i += 1
    return queue, i


@torch.jit.script
def cpu_top8(scores: Tensor) -> Tensor:
    # PyTorch CPU 对 43 取 8 使用 libstdc++ nth_element，随后只排序前 7 项。
    queue = torch.arange(43, dtype=torch.long)
    first, last, depth, nth = 0, 43, 10, 7
    while last - first > 3 and depth > 0:
        depth -= 1
        queue, cut = partition(queue, scores, first, last)
        if cut <= nth:
            first = cut
        else:
            last = cut
    if last - first > 3:
        length = nth + 1 - first
        for parent in range((length - 2) // 2, -1, -1):
            queue = adjust_heap(queue, scores, first, parent, length, queue[first + parent])
        for i in range(nth + 1, last):
            if bool(scores[queue[i]] < scores[queue[first]]):
                item = queue[i]
                queue = put(queue, i, queue[first])
                queue = adjust_heap(queue, scores, first, 0, length, item)
        queue = swap(queue, first, nth)
    else:
        queue = insertion(queue, scores, first, last)
    return insertion(queue, scores, 0, nth)[:8]


@torch.jit.script
def nearest(scores: Tensor) -> Tuple[Tensor, Tensor]:
    values, indices = torch.topk(scores, 9, dim=1, largest=False, sorted=True)
    # 只有第 8、9 项并列才影响选中的轨迹集合。
    if bool(values[0, 7] == values[0, 8]):
        chosen = cpu_top8(scores[0]).reshape(1, 8)
        return scores.gather(1, chosen), chosen
    return values[:, :8], indices[:, :8]


def export_model(actor):
    torch.onnx.register_custom_op_symbolic("aten::diag", diag, OPSET)
    torch.onnx.register_custom_op_symbolic("aten::linalg_solve", solve, OPSET)
    torch.onnx.register_custom_op_symbolic("aten::atan2", atan2, OPSET)
    model_file = BytesIO()
    torch.onnx.export(actor, (torch.zeros(INPUT["shape"], dtype=torch.float32),), model_file,
                      opset_version=OPSET, input_names=[INPUT["name"]], output_names=[OUTPUT["name"]])
    model = onnx.load_model_from_string(model_file.getvalue())
    tie_file = BytesIO()
    torch.onnx.export(nearest, (torch.zeros(1, 43, dtype=torch.float32),), tie_file,
                      opset_version=OPSET, input_names=["scores"], output_names=["values", "indices"])
    tie = onnx.load_model_from_string(tie_file.getvalue())
    domain, operation = "org.gymdog.export", "NearestEight"
    model.functions.append(helper.make_function(domain, operation, ["scores"], ["values", "indices"],
                                                 tie.graph.node, [helper.make_opsetid("", OPSET)]))
    model.opset_import.append(helper.make_opsetid(domain, 1))
    sites = [node for node in model.graph.node if node.op_type == "TopK"]
    if len(sites) != 4 or tie.graph.initializer:
        raise ValueError("URDF4 prior graph changed, review its fixed nearest-eight operations")
    removed = set()
    for node in sites:
        removed.add(node.input[1])
        node.domain = domain
        node.op_type = operation
        del node.input[1:]
        del node.attribute[:]
    used = {name for node in model.graph.node for name in node.input}
    for initializer in list(model.graph.initializer):
        if initializer.name in removed - used:
            model.graph.initializer.remove(initializer)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torchscript", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    source = args.torchscript.read_bytes()
    source_identity = hashlib.sha256(source).hexdigest()
    if source_identity != contract["torchscript_sha256"]:
        raise ValueError("Export source differs from the confirmed TorchScript model")
    torch.set_num_threads(1)
    actor = torch.jit.load(BytesIO(source), map_location="cpu").eval()
    onnx_bytes = export_model(actor)
    contract["onnx"] = dict(file=args.output.name, sha256=hashlib.sha256(onnx_bytes).hexdigest(),
                            source_torchscript_sha256=source_identity, opset=OPSET, provider=PROVIDER,
                            intra_op_threads=1, inter_op_threads=1, input=INPUT, output=OUTPUT)
    args.output.write_bytes(onnx_bytes)
    args.contract.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported {args.output}: {contract['onnx']['sha256']}")


if __name__ == "__main__":
    main()
