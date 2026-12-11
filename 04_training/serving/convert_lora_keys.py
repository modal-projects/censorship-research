#!/usr/bin/env python3
"""Convert a LoRA adapter weights file (adapter_model.safetensors) between two key layouts.

    plain   tensor names as the training service wrote them, for example
            layers.0.attn.wkv.lora_A.weight
    peft    the same names with "base_model.model." in front, which the Hugging Face PEFT
            library expects

Only the names in the safetensors header change. The tensor data is copied byte for byte, so the
order, dtype, shape and data offsets of every tensor stay the same. The file is read and written
in chunks; the tensor data is never held in memory.

    python3 convert_lora_keys.py --to peft  <input.safetensors> <output.safetensors>
    python3 convert_lora_keys.py --to plain <input.safetensors> <output.safetensors>
    python3 convert_lora_keys.py --check    <a.safetensors> <b.safetensors>

Exit status: 0 = written, or the check passed; 1 = the check found a difference;
2 = refused, or a file is not a valid safetensors file.

Python 3.9 or newer, standard library only.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

PREFIX = "base_model.model."
METADATA = "__metadata__"      # optional free-text block of the format; it is not a tensor
CHUNK = 1 << 23                # 8 MiB per read
MAX_HEADER = 100_000_000       # the safetensors library refuses a larger header
ITEM_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
              "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}


class Refused(Exception):
    """The script will not go on: a file is not valid, or the request would lose something."""


class Parsed:
    """The header of one safetensors file."""

    def __init__(self, path, size, head, raw, header, tensors):
        self.path = path
        self.size = size            # bytes in the file
        self.head = head            # the 8 bytes that hold the header length
        self.raw = raw              # the header bytes as they are in the file
        self.header = header        # the parsed header, in file order
        self.tensors = tensors      # [(name, dtype, shape, begin, end)], in header order
        self.data_bytes = size - 8 - len(raw)
        self.has_metadata = METADATA in header
        with_prefix = sum(1 for t in tensors if t[0].startswith(PREFIX))
        self.with_prefix = with_prefix
        if not tensors:
            self.layout = "empty"
        elif with_prefix == len(tensors):
            self.layout = "peft"
        elif with_prefix == 0:
            self.layout = "plain"
        else:
            self.layout = "mixed"

    def describe(self):
        return (f"layout {self.layout}, {_tensors(len(self.tensors))}, header {len(self.raw):,} bytes, "
                f"data {self.data_bytes:,} bytes, "
                f"{'with a' if self.has_metadata else 'no'} metadata block")


def _object_without_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"the name {key!r} occurs twice")
        obj[key] = value
    return obj


def _tensors(count):
    return f"{count:,} tensor{'' if count == 1 else 's'}"


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_header(f, path):
    """Read and validate the header of an open safetensors file. Leaves f at the first data byte."""
    size = os.fstat(f.fileno()).st_size
    head = f.read(8)
    if len(head) != 8:
        raise Refused(f"{path}: truncated: {size} bytes is too short for a safetensors file")
    (header_len,) = struct.unpack("<Q", head)
    if header_len > size - 8:
        raise Refused(f"{path}: truncated, or not a safetensors file: the first 8 bytes announce a header "
                      f"of {header_len:,} bytes, but only {size - 8:,} bytes follow")
    if header_len > MAX_HEADER:
        raise Refused(f"{path}: the header has {header_len:,} bytes; the format allows {MAX_HEADER:,}")
    raw = f.read(header_len)
    if len(raw) != header_len:
        raise Refused(f"{path}: truncated: short read of the header")
    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_object_without_duplicates)
    except (ValueError, RecursionError) as err:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise Refused(f"{path}: the header is not valid JSON: {err}") from None
    if not isinstance(header, dict):
        raise Refused(f"{path}: the header is valid JSON but not an object of tensor entries")

    tensors = []
    for name, info in header.items():
        if name == METADATA:
            continue
        if not isinstance(info, dict):
            raise Refused(f"{path}: the header entry {name!r} is not an object")
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if (not isinstance(dtype, str) or not isinstance(shape, list) or not all(map(_is_count, shape))
                or not isinstance(offsets, list) or len(offsets) != 2 or not all(map(_is_count, offsets))
                or offsets[0] > offsets[1]):
            raise Refused(f"{path}: the header entry {name!r} has no valid dtype, shape and data_offsets")
        begin, end = offsets
        if dtype in ITEM_BYTES:
            count = 1
            for dim in shape:
                count *= dim
            if count * ITEM_BYTES[dtype] != end - begin:
                raise Refused(f"{path}: tensor {name!r}: dtype {dtype} and shape {shape} need "
                              f"{count * ITEM_BYTES[dtype]:,} bytes, the offsets give {end - begin:,}")
        tensors.append((name, dtype, tuple(shape), begin, end))

    # The data section must be the tensors one after the other with nothing between or after them
    # (the safetensors library asks for the same). Then no byte escapes the copy or the comparison.
    position = 0
    for name, _dtype, _shape, begin, end in sorted(tensors, key=lambda t: (t[3], t[4])):
        if begin != position:
            raise Refused(f"{path}: the tensor data has a gap or an overlap at {name!r}")
        position = end
    data_bytes = size - 8 - header_len
    if position > data_bytes:
        raise Refused(f"{path}: truncated: the header describes {position:,} bytes of tensor data, "
                      f"the file holds {data_bytes:,}")
    if position < data_bytes:
        raise Refused(f"{path}: {data_bytes - position:,} bytes follow the last tensor")
    return Parsed(path, size, head, raw, header, tensors)


def read_exactly(f, count, path):
    """Yield the next count bytes of f in chunks; an early end of the file is an error."""
    left = count
    while left:
        chunk = f.read(min(CHUNK, left))
        if not chunk:
            raise Refused(f"{path}: truncated: the file ended {left:,} bytes early while it was read")
        left -= len(chunk)
        yield chunk


def build_header(parsed, target):
    """The header bytes of the output: the input's entries in the same order under the new names.

    Compact JSON, padded with spaces to a multiple of 8 bytes. A metadata block, if the input has
    one, is kept as it is."""
    new_header = {}
    for name, info in parsed.header.items():
        if name == METADATA:
            new_name = name
        elif target == "peft":
            new_name = PREFIX + name
        else:
            new_name = name[len(PREFIX):]
        if new_name in new_header or (new_name == METADATA and name != METADATA):
            raise Refused(f"{parsed.path}: the new name of {name!r} is taken: {new_name!r}")
        new_header[new_name] = info
    try:
        raw = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as err:
        raise Refused(f"{parsed.path}: a tensor name is not valid text: {err}") from None
    raw += b" " * ((8 - len(raw) % 8) % 8)
    if len(raw) > MAX_HEADER:
        raise Refused(f"the new header would have {len(raw):,} bytes; the format allows {MAX_HEADER:,}")
    return raw


def convert(target, src, dst, force):
    if os.path.lexists(dst):
        if os.path.isdir(dst):
            raise Refused(f"{dst}: the output is a folder; give a file name")
        if os.path.exists(dst) and os.path.samefile(src, dst):
            raise Refused("input and output are the same file; the conversion needs a second file")
        if not force:
            raise Refused(f"{dst}: the output exists; nothing written (use --force to replace it)")
    partial = dst + ".partial"
    with open(src, "rb") as f:
        parsed = read_header(f, src)
        count = len(parsed.tensors)
        if parsed.layout == "empty":
            raise Refused(f"{src}: the file holds no tensors")
        if parsed.layout == "mixed":
            examples = [t[0] for t in parsed.tensors if not t[0].startswith(PREFIX)][:2]
            raise Refused(f"{src}: mixed layout: {parsed.with_prefix:,} of {count:,} tensor names start with "
                          f"{PREFIX!r} and {count - parsed.with_prefix:,} do not (for example "
                          f"{', '.join(map(repr, examples))}); nothing written")
        if parsed.layout == target:
            raise Refused(f"{src}: the file is already in the {target} layout "
                          f"({'all' if target == 'peft' else 'none'} of its {count:,} tensor names "
                          f"start{'' if target == 'peft' else 's'} with {PREFIX!r}); nothing written")
        raw = build_header(parsed, target)
        head = struct.pack("<Q", len(raw))
        in_hash = hashlib.sha256(parsed.head + parsed.raw)
        out_hash = hashlib.sha256(head + raw)
        out_size = 8 + len(raw) + parsed.data_bytes
        try:
            with open(partial, "wb") as out:
                out.write(head)
                out.write(raw)
                for chunk in read_exactly(f, parsed.data_bytes, src):
                    in_hash.update(chunk)
                    out_hash.update(chunk)
                    out.write(chunk)
                if f.read(1):
                    raise Refused(f"{src}: the file grew while it was read")
                out.flush()
                os.fsync(out.fileno())
            if os.path.getsize(partial) != out_size:
                raise Refused(f"{partial}: wrote {os.path.getsize(partial):,} bytes, expected {out_size:,}")
            if not force and os.path.lexists(dst):
                raise Refused(f"{dst}: the output appeared during the run; nothing replaced")
            os.replace(partial, dst)
        except BaseException:
            try:
                os.remove(partial)
            except OSError:
                pass
            raise
    print(f"converted {_tensors(count)} from the {parsed.layout} layout to the {target} layout")
    print(f"input:  {src}")
    print(f"  {parsed.describe()}")
    print(f"  size   {parsed.size:,} bytes")
    print(f"  sha256 {in_hash.hexdigest()}")
    print(f"output: {dst}")
    print(f"  layout {target}, {_tensors(count)}, header {len(raw):,} bytes, data {parsed.data_bytes:,} bytes, "
          f"{'with a' if parsed.has_metadata else 'no'} metadata block")
    print(f"  size   {out_size:,} bytes")
    print(f"  sha256 {out_hash.hexdigest()}  (of the bytes as they were written)")
    return 0


def tensor_pass(path):
    """One sequential read of a file: SHA-256 of the file, of its data section and of each tensor."""
    with open(path, "rb") as f:
        parsed = read_header(f, path)
        whole = hashlib.sha256(parsed.head + parsed.raw)
        data = hashlib.sha256()
        digests = {}
        for name, _dtype, _shape, begin, end in sorted(parsed.tensors, key=lambda t: (t[3], t[4])):
            one = hashlib.sha256()
            for chunk in read_exactly(f, end - begin, path):
                one.update(chunk)
                data.update(chunk)
                whole.update(chunk)
            digests[name] = one.digest()
        if f.read(1):
            raise Refused(f"{path}: the file grew while it was read")
    parsed.sha256 = whole.hexdigest()
    parsed.data_sha256 = data.hexdigest()
    parsed.digests = digests
    return parsed


def check(path_a, path_b):
    sides = []
    for label, path in (("a", path_a), ("b", path_b)):
        parsed = tensor_pass(path)
        print(f"{label}: {path}")
        print(f"  {parsed.describe()}")
        print(f"  size   {parsed.size:,} bytes")
        print(f"  sha256 {parsed.sha256}")
        print(f"  sha256 of the data section {parsed.data_sha256}")
        if parsed.layout in ("mixed", "empty"):
            raise Refused(f"{path}: {parsed.layout} layout; the check needs a file that is all plain or all peft")
        cut = len(PREFIX) if parsed.layout == "peft" else 0
        sides.append((parsed, [t[0][cut:] for t in parsed.tensors], cut))
    (a, names_a, cut_a), (b, names_b, cut_b) = sides

    failed = []

    def compare(what, bad):
        if bad:
            failed.append(what)
            shown = ", ".join(bad[:5]) + (", ..." if len(bad) > 5 else "")
            print(f"  DIFFERENT  {what}: {len(bad):,} ({shown})")
        else:
            print(f"  same       {what}")

    print(f"comparison (names after removing the prefix {PREFIX!r}):")
    set_a, set_b = set(names_a), set(names_b)
    compare("tensor names", [f"only in a: {n}" for n in names_a if n not in set_b]
            + [f"only in b: {n}" for n in names_b if n not in set_a])
    common = [n for n in names_a if n in set_b]
    row_a = {t[0][cut_a:]: t for t in a.tensors}
    row_b = {t[0][cut_b:]: t for t in b.tensors}
    order_bad = [] if names_a == names_b else [
        f"position {i}: {x} / {y}" for i, (x, y) in enumerate(zip(names_a, names_b)) if x != y] or ["length"]
    compare("order of the names in the header", order_bad)
    compare("dtype", [n for n in common if row_a[n][1] != row_b[n][1]])
    compare("shape", [n for n in common if row_a[n][2] != row_b[n][2]])
    compare("data offsets", [n for n in common if row_a[n][3:] != row_b[n][3:]])
    compare("bytes of each tensor (SHA-256 per tensor)",
            [n for n in common if a.digests[row_a[n][0]] != b.digests[row_b[n][0]]])
    compare("data section (SHA-256 over all tensor bytes)",
            [] if a.data_sha256 == b.data_sha256 else ["the two hashes above"])
    if a.has_metadata or b.has_metadata:
        same = a.header.get(METADATA) == b.header.get(METADATA)
        print(f"  note       metadata blocks {'are equal' if same else 'DIFFER'} (not part of the tensor check)")
    if a.sha256 == b.sha256:
        print("  note       the two files are byte-identical")
    elif a.layout == b.layout:
        print(f"  note       both files are in the {a.layout} layout")
    if failed:
        print("RESULT: FAIL - the two files do not hold the same tensors; see the lines marked DIFFERENT")
        return 1
    print(f"RESULT: PASS - {_tensors(len(names_a))}: same names apart from the prefix, same order, dtype, "
          f"shape, data offsets and data bytes")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a LoRA adapter_model.safetensors between the plain key layout and the PEFT "
                    f"key layout (names with {PREFIX!r} in front), or check that two files hold the same "
                    "tensors. Only names change; the tensor data is copied byte for byte.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--to", choices=("peft", "plain"), help="write FIRST in this layout to SECOND")
    mode.add_argument("--check", action="store_true",
                      help="compare FIRST and SECOND: same tensors apart from the prefix")
    parser.add_argument("--force", action="store_true", help="with --to: replace an existing output file")
    parser.add_argument("first", metavar="FIRST", help="input file (--to), or file a (--check)")
    parser.add_argument("second", metavar="SECOND", help="output file (--to), or file b (--check)")
    args = parser.parse_args(argv)
    try:
        if args.check:
            return check(args.first, args.second)
        return convert(args.to, args.first, args.second, args.force)
    except Refused as err:
        print(f"error: {err}", file=sys.stderr)
    except OSError as err:
        print(f"error: {err}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
