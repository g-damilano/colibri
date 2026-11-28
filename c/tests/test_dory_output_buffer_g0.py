import struct
import unittest
from tools import dory_output_buffer_g0 as g0


def packed(rows,count):
    bound=max([1]+[len(s.encode())+1 for s,_ in rows.values()])
    data=struct.pack("<4sII",b"DOB1",count,bound)
    for i in range(count):
        s,a=rows.get(i,("",False));p=g0.payload(s,a)
        data+=struct.pack("<II",len(s.encode())+1,len(p))+p
    return data


class OutputBufferG0Tests(unittest.TestCase):
    def test_source_order_and_synchronous_length_writer(self):
        r=g0.source_contract()
        self.assertTrue(r["per_emitted_non_EOS_token_malloc_free"])
        self.assertTrue(r["writer_consumes_explicit_length_before_return"])

    def test_byte_map_literal_added_empty_and_NUL(self):
        self.assertEqual(g0.payload("ĠaĊĀ",False),b" a\n\0")
        self.assertEqual(g0.payload("🐦",False),b"")
        self.assertEqual(g0.payload("🐦",True),"🐦".encode())
        self.assertEqual(g0.payload("",False),b"")
        rows=g0.table(dict(model=dict(vocab={"Ġ":0,"x":1,"":2}),
                          added_tokens=[dict(id=1,content="literal\0ignored")]))
        self.assertEqual(rows[1],("literal",True))

    def test_full_buffer_validation_and_missing_ID(self):
        rows={0:("ĠaĊĀ",False),1:("🐦",True),2:("",True)}
        r=g0.validate(packed(rows,4),rows,4)
        self.assertEqual(r["token_ids"],4)
        self.assertEqual(r["zero_length_ids"],2)
        self.assertEqual(r["embedded_NUL_output_ids"],1)
        self.assertEqual(r["reusable_capacity_bytes"],8)

    def test_corrupt_headers_bytes_lengths_and_trailing_records_reject(self):
        rows={0:("Ġa",False),1:("text",True)};data=packed(rows,2)
        for bad in(data[:8],b"bad!"+data[4:],data[:-1],data+b"x",
                   data[:12]+struct.pack("<I",1)+data[16:],
                   data[:20]+b"X"+data[21:],
                   data[:8]+struct.pack("<I",999)+data[12:]):
            with self.subTest(size=len(bad)),self.assertRaises(ValueError):g0.validate(bad,rows,2)

    def test_byte_level_inverse_is_complete(self):
        chars=list(map(chr,list(range(33,127))+list(range(161,173))+list(range(174,256))))
        chars+=list(map(chr,range(256,324)))
        out=g0.payload("".join(chars),False)
        self.assertEqual(len(out),256)
        self.assertEqual(set(out),set(range(256)))

    def test_malformed_ID_table_rejects(self):
        for vocab in({"a":-1},{"a":131072},{"a":True},{"a":0,"b":0}):
            with self.subTest(vocab=vocab),self.assertRaises(ValueError):
                g0.table(dict(model=dict(vocab=vocab)))
