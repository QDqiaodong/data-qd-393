"""Assemble bounded packets from CRC-checked Ogg pages."""

import struct
from dataclasses import dataclass, field

HEADER = struct.Struct('<4sBBqIIIB')
CONTINUED, BOS, EOS = 1, 2, 4
PACKET_LIMIT = 1 << 20


class OggError(ValueError):
    pass


def crc_entry(value):
    value <<= 24
    for _ in range(8):
        value = ((value << 1) ^ (0x04C11DB7 if value & 0x80000000 else 0)) & 0xFFFFFFFF
    return value


CRC = tuple(crc_entry(n) for n in range(256))


def checksum(data):
    value = 0
    for octet in data:
        value = ((value << 8) & 0xFFFFFFFF) ^ CRC[(value >> 24) ^ octet]
    return value


@dataclass(frozen=True)
class Packet:
    serial: int
    page: int
    data: bytes
    granule: int | None


@dataclass
class LogicalStream:
    sequence: int = 0
    ended: bool = False
    pending: bytearray = field(default_factory=bytearray)

    def consume(self, flags, sequence, lacing, payload):
        if self.ended or sequence != self.sequence or bool(flags & CONTINUED) != bool(self.pending):
            raise OggError('page sequence or continuation mismatch')
        completed = []
        offset = 0
        for length in lacing:
            if len(self.pending) + length > PACKET_LIMIT:
                raise OggError('packet exceeds 1 MiB')
            self.pending.extend(payload[offset:offset + length])
            offset += length
            if length < 255:
                completed.append(bytes(self.pending))
                self.pending.clear()
        if flags & EOS and self.pending:
            raise OggError('stream ended with a partial packet')
        self.ended = bool(flags & EOS)
        self.sequence = (sequence + 1) & 0xFFFFFFFF
        return completed


def exact(source, size):
    result = source.read(size)
    if len(result) != size:
        raise OggError('truncated Ogg page')
    return result


def packets(source):
    """Yield checked packets in completion order from a blocking binary stream."""
    streams = {}
    while raw := source.read(HEADER.size):
        if len(raw) != HEADER.size:
            raise OggError('truncated Ogg page header')
        magic, version, flags, granule, serial, sequence, expected, count = HEADER.unpack(raw)
        if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
            raise OggError('invalid Ogg page header')
        lacing = exact(source, count)
        payload = exact(source, sum(lacing))
        if checksum(raw[:22] + b'\0' * 4 + raw[26:] + lacing + payload) != expected:
            raise OggError('Ogg page checksum mismatch')
        if flags & BOS:
            if serial in streams or sequence != 0 or len(streams) >= 32:
                raise OggError('invalid or excessive logical streams')
            streams[serial] = LogicalStream()
        if serial not in streams:
            raise OggError('missing beginning of logical stream')
        completed = streams[serial].consume(flags, sequence, lacing, payload)
        if not completed and granule != -1:
            raise OggError('granule without a complete packet')
        for n, packet in enumerate(completed):
            end = granule if n == len(completed) - 1 and granule >= 0 else None
            yield Packet(serial, sequence, packet, end)
    if not streams or any(not stream.ended for stream in streams.values()):
        raise OggError('missing logical stream end')
