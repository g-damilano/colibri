import ctypes as C
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from tools import dory_tdh_schema_audit as audit


def descriptor():
    return audit.Descriptor(30, 0, 17, 0, 3, 20, 0x4000000000000840)


def schema():
    header = audit.Info()
    header.provider = audit.GUID.from_buffer_copy(uuid.UUID(audit.PROVIDER).bytes_le)
    header.descriptor = descriptor()
    header.property_count = header.top_level_count = 1
    prop = header.properties[0]
    prop.name = C.sizeof(header)
    prop.type_a, prop.type_b, prop.count = 8, 8, 1
    return bytes(header) + "Context".encode("utf-16-le") + b"\0\0"


class SchemaTests(unittest.TestCase):
    def test_actual_sdk_abi_cpu_only(self):
        if sys.platform != "win32":
            self.skipTest("Windows SDK CPU ABI check")
        setup = Path(os.environ.get("DORY_MSVC_SETUP", str(
            Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode/dory-msvc/setup_x64.cmd")))
        if not setup.exists():
            self.skipTest("private MSVC setup unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "abi.cpp").write_text(r'''
#include <windows.h>
#include <tdh.h>
#include <cstdio>
#include <cstddef>
int main() {
  std::printf("{\"descriptor\":%zu,\"property\":%zu,\"info\":%zu,"
              "\"property_array_offset\":%zu,\"provider_array_offset\":%zu,"
              "\"property_count_offset\":%zu,\"task_offset\":%zu}\n",
     sizeof(EVENT_DESCRIPTOR),sizeof(EVENT_PROPERTY_INFO),sizeof(TRACE_EVENT_INFO),
     offsetof(TRACE_EVENT_INFO,EventPropertyInfoArray),
     offsetof(PROVIDER_EVENT_INFO,EventDescriptorsArray),
     offsetof(TRACE_EVENT_INFO,PropertyCount),offsetof(TRACE_EVENT_INFO,TaskNameOffset));
}
''')
            (root / "build.cmd").write_text(
                f'@echo off\ncall "{setup}"\nif errorlevel 1 exit /b 1\n'
                'cl /nologo /EHsc /std:c++17 /W3 /WX abi.cpp /Fe:abi.exe\nexit /b %errorlevel%\n')
            build = subprocess.run(["cmd", "/d", "/c", "build.cmd"], cwd=root,
                                   capture_output=True, timeout=60,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode, 0, build.stdout.decode(errors="replace") + build.stderr.decode(errors="replace"))
            result = subprocess.run([str(root / "abi.exe")], capture_output=True, timeout=10,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), dict(
                descriptor=C.sizeof(audit.Descriptor), property=C.sizeof(audit.Property),
                info=C.sizeof(audit.Info), property_array_offset=audit.Info.properties.offset,
                provider_array_offset=8, property_count_offset=audit.Info.property_count.offset,
                task_offset=audit.Info.task_name.offset))

    def test_manifest_version_identity_and_fields(self):
        row = audit.parse_info(schema(), descriptor())
        self.assertEqual(row["properties"][0]["name"], "Context")
        self.assertEqual(row["properties"][0]["in_type"], 8)
        bad = descriptor()
        bad.version = 1
        with self.assertRaisesRegex(ValueError, "descriptor identity"):
            audit.parse_info(schema(), bad)
        data = bytearray(schema())
        struct.pack_into("<I", data, audit.Info.decoding_source.offset, 1)
        with self.assertRaisesRegex(ValueError, "decoding source"):
            audit.parse_info(data, descriptor())

    def test_zero_properties_and_bounds(self):
        header = audit.Info()
        header.provider = audit.GUID.from_buffer_copy(uuid.UUID(audit.PROVIDER).bytes_le)
        header.descriptor = descriptor()
        self.assertEqual(audit.parse_info(bytes(header)[:audit.Info.properties.offset],
                                         descriptor())["property_count"], 0)
        for offset, value, reason in (
                (audit.Info.property_count.offset, 4097, "property bounds"),
                (audit.Info.top_level_count.offset, 2, "property bounds"),
                (audit.Info.properties.offset + 4, 2, "string offset"),
                (audit.Info.properties.offset + 4, 9999, "string offset")):
            with self.subTest(reason=reason):
                data = bytearray(schema())
                struct.pack_into("<I", data, offset, value)
                with self.assertRaisesRegex(ValueError, reason):
                    audit.parse_info(data, descriptor())
        with self.assertRaisesRegex(ValueError, "unterminated"):
            audit.parse_info(schema()[:-2], descriptor())

    def test_struct_and_parameter_unions_are_indices_not_literal_types(self):
        data = bytearray(schema())
        offset = audit.Info.properties.offset
        struct.pack_into("<I", data, offset, 1)
        struct.pack_into("<HH", data, offset + 8, 0, 1)
        self.assertEqual(audit.parse_info(data, descriptor())["properties"][0]["struct_members"], 1)
        struct.pack_into("<HH", data, offset + 8, 1, 1)
        with self.assertRaisesRegex(ValueError, "struct member"):
            audit.parse_info(data, descriptor())
        for flag, field in ((4, 16), (2, 18)):
            with self.subTest(flag=flag):
                data = bytearray(schema())
                struct.pack_into("<I", data, offset, flag)
                struct.pack_into("<H", data, offset + field, 1)
                with self.assertRaisesRegex(ValueError, "property index"):
                    audit.parse_info(data, descriptor())

    def test_descriptor_inventory_bounds_and_duplicates(self):
        data = struct.pack("<II", 1, 0) + bytes(descriptor())
        self.assertEqual(len(audit.provider_descriptors(data)), 1)
        with self.assertRaisesRegex(ValueError, "bounds"):
            audit.provider_descriptors(data[:8])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.provider_descriptors(struct.pack("<II", 2, 0) + bytes(descriptor()) * 2)

    def test_bounded_two_call_protocol(self):
        calls = []
        def api(buffer, size):
            calls.append(buffer is None)
            if buffer is None:
                size._obj.value = 4
                return 122
            C.memmove(buffer, b"abcd", 4)
            return 0
        self.assertEqual(audit.bounded_call(api, ()), b"abcd")
        self.assertEqual(calls, [True, False])
        def oversize(buffer, size):
            size._obj.value = audit.MAX_BUFFER + 1
            return 122
        with self.assertRaisesRegex(ValueError, "TDH size"):
            audit.bounded_call(oversize, ())
        failed_calls = []
        def changed(buffer, size):
            failed_calls.append(buffer is None)
            size._obj.value = 4
            return 122  # Second call fails too; do not loop/retry indefinitely.
        with self.assertRaisesRegex(ValueError, "TDH read"):
            audit.bounded_call(changed, ())
        self.assertEqual(failed_calls, [True, False])

    def test_custom_schema_bounds_not_custom_payload_decoding(self):
        data = bytearray(schema())
        offset = len(data)
        struct.pack_into("<I", data, audit.Info.properties.offset, 0x80)
        struct.pack_into("<I", data, audit.Info.properties.offset + 12, offset)
        data.extend(struct.pack("<HH", 5, 2) + b"ab")
        self.assertEqual(audit.parse_info(data, descriptor())["properties"][0]["custom_schema_offset"], offset)
        struct.pack_into("<H", data, offset + 2, 65535)
        with self.assertRaisesRegex(ValueError, "custom schema bounds"):
            audit.parse_info(data, descriptor())

    def test_partial_read_is_failed_not_an_empty_inventory(self):
        raw = struct.pack("<II", 1, 0) + bytes(descriptor())
        def enum(guid, buffer, size):
            size._obj.value = len(raw)
            if buffer is None:
                return 122
            C.memmove(buffer, raw, len(raw))
            return 0
        def missing(guid, event, buffer, size):
            return 1168
        fake = SimpleNamespace(TdhEnumerateManifestProviderEvents=enum,
                               TdhGetManifestEventInformation=missing)
        with tempfile.TemporaryDirectory() as tmp:
            with (patch.object(audit.sys, "platform", "win32"),
                  patch.object(audit.C, "WinDLL", return_value=fake, create=True)):
                result = audit.collect(Path(tmp) / "metadata")
        self.assertFalse(result["passed"])
        self.assertFalse(result["all_schema_reads_succeeded"])
        self.assertEqual(result["descriptors"], 1)
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["gpu_execution"], "HOLD")
