"""Synthetic opaque packets in a multiplexed Ogg stream."""

import struct

from ogg import BOS, CONTINUED, EOS, HEADER, checksum


def page(serial, seq, flags, granule, lengths, payload):
    assert sum(lengths) == len(payload)
    data = bytearray(HEADER.pack(b'OggS', 0, flags, granule, serial, seq, 0, len(lengths)))
    data.extend(bytes(lengths))
    data.extend(payload)
    struct.pack_into('<I', data, 22, checksum(data))
    return data


def sample():
    a = page(7, 0, BOS, -1, [255], b'A' * 255)
    b = page(8, 0, BOS | EOS, 50, [3], b'aux')
    c = page(7, 1, CONTINUED | EOS, 100, [5, 0, 2], b'firstOK')
    return bytes(a + b + c)
