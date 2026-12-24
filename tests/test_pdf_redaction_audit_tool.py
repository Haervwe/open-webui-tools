import base64
import json
import unittest
import zlib

from tools.pdf_redaction_audit_tool import Tools, audit_pdf_bytes_stdlib


class TestPdfRedactionAuditTool(unittest.TestCase):
    def test_clean_pdf_returns_clean(self):
        raw = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"
        res = json.loads(Tools().audit_pdf_base64_locally(base64.b64encode(raw).decode()))
        self.assertTrue(res["valid_pdf_header"])
        self.assertEqual(res["risk_level"], "clean")
        self.assertEqual(res["findings"], [])

    def test_black_box_overlay_and_canary_returns_high(self):
        raw = (
            b"%PDF-1.7\n1 0 obj << /Author (Alice) >> stream\n"
            b"BT (SYNTH-CANARY-9942) Tj ET 0 0 0 rg 10 10 120 20 re f\n"
            b"endstream\n%%EOF\n%%EOF\n"
        )
        res = audit_pdf_bytes_stdlib(raw, canary="SYNTH-CANARY-9942")
        self.assertEqual(res["risk_level"], "high")
        self.assertTrue(res["signals"]["possible_overlay_redaction_risk"])
        self.assertTrue(res["signals"]["canary_found_in_bytes"])
        self.assertTrue(res["signals"]["incremental_updates"])
        self.assertEqual(res["signals"]["info_metadata"].get("Author"), "Alice")

    def test_flate_compressed_stream_detected(self):
        compressed = zlib.compress(b"BT (SECRET-FLATE) Tj ET 0 0 0 rg 0 0 50 10 re f")
        raw = b"%PDF-1.7\n1 0 obj << /Filter /FlateDecode >> stream\n" + compressed + b"\nendstream\n%%EOF\n"
        res = audit_pdf_bytes_stdlib(raw, canary="SECRET-FLATE")
        self.assertEqual(res["risk_level"], "high")
        self.assertEqual(res["signals"]["flate_streams_decompressed"], 1)
        self.assertTrue(res["signals"]["canary_found_in_bytes"])

    def test_invalid_base64_returns_error(self):
        res = json.loads(Tools().audit_pdf_base64_locally("!!!not-base64!!!"))
        self.assertEqual(res["risk_level"], "error")
        self.assertFalse(res["valid_pdf_header"])


if __name__ == "__main__":
    unittest.main()
