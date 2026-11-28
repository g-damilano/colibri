"""Read installed manifest schemas through TDH only. Never starts/consumes traces."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import uuid


PROVIDER = "802ec45a-1e99-4b83-9920-87c98277ba9d"
MAX_BUFFER = 4 * 1024 * 1024
U8, U16, U32, U64 = C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64


class GUID(C.Structure):
    _fields_ = [("a", U32), ("b", U16), ("c", U16), ("d", U8 * 8)]


class Descriptor(C.Structure):
    _fields_ = [("id", U16), ("version", U8), ("channel", U8), ("level", U8),
                ("opcode", U8), ("task", U16), ("keyword", U64)]


class Property(C.Structure):
    # Preserve the eight-byte type union, count/length unions and Tags raw.
    _fields_ = [("flags", U32), ("name", U32), ("type_a", U16), ("type_b", U16),
                ("type_offset", U32), ("count", U16), ("length", U16), ("tags", U32)]


class Info(C.Structure):
    _fields_ = [("provider", GUID), ("event_guid", GUID), ("descriptor", Descriptor),
                ("decoding_source", U32)] + [(n, U32) for n in (
                    "provider_name", "level_name", "channel_name", "keywords_name",
                    "task_name", "opcode_name", "event_message", "provider_message",
                    "binary_xml_offset", "binary_xml_size", "event_name", "attributes",
                    "property_count", "top_level_count", "flags")] + [("properties", Property * 1)]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def descriptor_dict(value):
    return {name: getattr(value, name) for name, _ in Descriptor._fields_}


def provider_descriptors(data):
    require(8 <= len(data) <= MAX_BUFFER, "provider buffer size")
    count = int.from_bytes(data[:4], "little")
    require(count <= 4096 and 8 + count * C.sizeof(Descriptor) <= len(data), "descriptor array bounds")
    result = [Descriptor.from_buffer_copy(data, 8 + i * C.sizeof(Descriptor)) for i in range(count)]
    require(len({(x.id, x.version) for x in result}) == len(result), "duplicate descriptor identity")
    return result


def parse_info(data, expected):
    start = Info.properties.offset
    require(start <= len(data) <= MAX_BUFFER, "schema header bounds")
    # Header may legally contain zero properties: don't require sizeof(Info).
    header = Info.from_buffer_copy(data[:start] + bytes(C.sizeof(Info) - start))
    require(str(uuid.UUID(bytes_le=bytes(header.provider))) == PROVIDER, "schema provider identity")
    require(descriptor_dict(header.descriptor) == descriptor_dict(expected), "schema descriptor identity")
    require(header.decoding_source == 0, "not manifest/XML decoding source")
    count, top = header.property_count, header.top_level_count
    table_end = start + count * C.sizeof(Property)
    require(top <= count <= 4096 and table_end <= len(data), "schema property bounds")

    def text(offset):
        if offset == 0:
            return None
        require(table_end <= offset < len(data) and offset % 2 == 0, "schema string offset")
        stop = offset
        while stop + 2 <= len(data) and stop - offset <= 65536:
            if data[stop:stop + 2] == b"\0\0":
                return data[offset:stop].decode("utf-16-le")
            stop += 2
        raise ValueError("unterminated schema string")

    properties = []
    for i in range(count):
        p = Property.from_buffer_copy(data, start + i * C.sizeof(Property))
        row = dict(index=i, name=text(p.name), flags=p.flags, count_or_index=p.count,
                   length_or_index=p.length, tags_raw=p.tags)
        if p.flags & 1:
            require(p.type_a + p.type_b <= count, "struct member bounds")
            row.update(struct_start=p.type_a, struct_members=p.type_b)
        else:
            row.update(in_type=p.type_a, out_type=p.type_b)
            if p.flags & 0x80:
                require(table_end <= p.type_offset <= len(data) - 4, "custom schema offset")
                length = int.from_bytes(data[p.type_offset + 2:p.type_offset + 4], "little")
                require(p.type_offset + 4 + length <= len(data), "custom schema bounds")
                row["custom_schema_offset"] = p.type_offset
            else:
                row["map_name"] = text(p.type_offset)
        if p.flags & 4:
            require(p.count < count, "count property index")
        if p.flags & 2:
            require(p.length < count, "length property index")
        properties.append(row)
    if header.binary_xml_size:
        require(table_end <= header.binary_xml_offset and
                header.binary_xml_offset + header.binary_xml_size <= len(data), "binary XML bounds")
    return dict(descriptor=descriptor_dict(expected), decoding_source=header.decoding_source,
                provider_name=text(header.provider_name), task_name=text(header.task_name),
                opcode_name=text(header.opcode_name), event_name=text(header.event_name),
                template_flags=header.flags, property_count=count, top_level_count=top,
                properties=properties, metadata_bytes=len(data),
                metadata_sha256=hashlib.sha256(data).hexdigest())


def bounded_call(function, prefix):
    """Exactly two metadata API calls, with no session API or retry loop."""
    size = U32(0)
    status = function(*prefix, None, C.byref(size))
    require(status == 122 and 0 < size.value <= MAX_BUFFER, f"TDH size status={status}, bytes={size.value}")
    buffer = C.create_string_buffer(size.value)
    allocated = size.value
    status = function(*prefix, buffer, C.byref(size))
    require(status == 0 and 0 < size.value <= allocated, f"TDH read status={status}, bytes={size.value}")
    return bytes(buffer[:size.value])


def collect(output):
    require(sys.platform == "win32", "Windows metadata APIs required")
    output = Path(output)
    output.mkdir(exist_ok=False)
    tdh = C.WinDLL("tdh.dll", use_last_error=True)
    enum = tdh.TdhEnumerateManifestProviderEvents
    enum.argtypes, enum.restype = [C.POINTER(GUID), C.c_void_p, C.POINTER(U32)], U32
    info = tdh.TdhGetManifestEventInformation
    info.argtypes, info.restype = [C.POINTER(GUID), C.POINTER(Descriptor), C.c_void_p, C.POINTER(U32)], U32
    guid = GUID.from_buffer_copy(uuid.UUID(PROVIDER).bytes_le)
    raw = bounded_call(enum, (C.byref(guid),))
    (output / "descriptors.bin").write_bytes(raw)
    descriptors = provider_descriptors(raw)
    rows, failures = [], []
    for descriptor in descriptors:
        try:
            raw = bounded_call(info, (C.byref(guid), C.byref(descriptor)))
            (output / f"{descriptor.id}-{descriptor.version}.bin").write_bytes(raw)
            rows.append(parse_info(raw, descriptor))
        except (ValueError, UnicodeError) as error:
            failures.append(dict(descriptor=descriptor_dict(descriptor), error=str(error)))
    result = dict(passed=not failures, scope="TDH manifest metadata enumeration/parsing only; not trace/coverage",
                  descriptors=len(descriptors), schemas=rows, failures=failures,
                  all_schema_reads_succeeded=not failures,
                  source_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                  abi=dict(descriptor=C.sizeof(Descriptor), property=C.sizeof(Property),
                           info=C.sizeof(Info), property_array_offset=Info.properties.offset),
                  gpu_queries=0, trace_sessions_started=0, trace_events_consumed=0, gpu_runs=0,
                  actual_device_mapping=None, rundown_closure_verified=False,
                  final_watermark_verified=False, live_admission_qualified=False, gpu_execution="HOLD")
    (output / "schemas.private.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    row = collect(args.output)
    print(json.dumps({k: v for k, v in row.items() if k not in ("schemas", "failures")}, indent=2))
    raise SystemExit(0 if row["passed"] else 1)
