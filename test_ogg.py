from io import BytesIO
import unittest

from ogg import BOS, EOS, CONTINUED, OggError, Packet, checksum, packets
from sample import page, sample


class OggTests(unittest.TestCase):
    def test_known_crc_and_interleaved_packet_completion(self):
        self.assertEqual(checksum(b'123456789'), 0x89A1897F)
        result = list(packets(BytesIO(sample())))
        self.assertEqual(result, [Packet(8, 0, b'aux', 50), Packet(7, 1, b'A' * 255 + b'first', None),
                                  Packet(7, 1, b'', None), Packet(7, 1, b'OK', 100)])

    def test_truncation_and_crc_failure_keep_prior_complete_packet(self):
        for damaged in (sample()[:-1], sample()[:-1] + b'!'):
            stream = packets(BytesIO(damaged))
            self.assertEqual(next(stream).data, b'aux')
            with self.assertRaises(OggError):
                next(stream)

    def test_missing_continuation_sequence_rejected_even_with_valid_crc(self):
        first = page(1, 0, BOS, -1, [255], b'A' * 255)
        for flags, seq in ((EOS, 1), (EOS | CONTINUED, 2)):
            with self.subTest(flags=flags, seq=seq), self.assertRaisesRegex(OggError, 'continuation'):
                list(packets(BytesIO(first + page(1, seq, flags, 20, [0], b''))))

    def test_missing_end_and_incomplete_packet_at_end(self):
        with self.assertRaisesRegex(OggError, 'stream end'):
            list(packets(BytesIO(page(1, 0, BOS, 0, [1], b'x'))))
        with self.assertRaisesRegex(OggError, 'partial packet'):
            list(packets(BytesIO(page(1, 0, BOS | EOS, -1, [255], b'A' * 255))))
