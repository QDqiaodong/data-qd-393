"""Assemble bounded packets from CRC-checked Ogg pages."""

import fcntl
import os
import shutil
import struct
import tempfile
import threading
import zlib
from array import array
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO

HEADER = struct.Struct('<4sBBqIIIB')
CONTINUED, BOS, EOS = 1, 2, 4
PACKET_LIMIT = 1 << 20

# Exchange profile limits.
PAGE_BYTES_MIN = 300
PAGE_BYTES_MAX = 65307
PAGE_LIMIT_MIN = 1
PAGE_LIMIT_MAX = 64
EXCHANGE_PACKET_LIMIT = 16
EXCHANGE_STREAM_LIMIT = 4
EXCHANGE_PAYLOAD_LIMIT = 1 << 20
TICKET_LIMIT = 4
READ_BUDGET_MAX = 2 << 20
CATALOG_LIMIT = 1 << 14
CATALOG_MAGIC = b'OXC1'
CATALOG_VERSION = 1
MAX_FETCH_RANGES = 2
UINT32_MAX = 0xFFFFFFFF
INT64_MAX = (1 << 63) - 1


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


@dataclass(frozen=True)
class _ExchangePacket:
    serial: int
    ordinal: int
    data: bytes
    granule: int | None
    budget: int | None
    ticketed: bool


def _is_uint(value, bits):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= (1 << bits) - 1


def _validate_records(records, page_bytes, page_limit):
    if not isinstance(records, (list, tuple)):
        raise OggError('records must be a sequence')
    if not (1 <= len(records) <= EXCHANGE_PACKET_LIMIT):
        raise OggError('an exchange volume holds 1 to 16 packets')
    if not _is_uint(page_bytes, 32) or not (PAGE_BYTES_MIN <= page_bytes <= PAGE_BYTES_MAX):
        raise OggError('page_bytes out of range')
    if not _is_uint(page_limit, 32) or not (PAGE_LIMIT_MIN <= page_limit <= PAGE_LIMIT_MAX):
        raise OggError('page_limit out of range')

    prepared = []
    serials = set()
    ordinals = {}
    total_payload = 0
    tickets = 0
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) != 4:
            raise OggError('each record must be (serial, data, granule, read_budget)')
        serial, data, granule, budget = record
        if not _is_uint(serial, 32):
            raise OggError('serial must be an unsigned 32-bit integer')
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise OggError('packet data must be bytes')
        data = bytes(data)
        if granule is not None and (not isinstance(granule, int) or isinstance(granule, bool)
                                    or not (0 <= granule <= INT64_MAX)):
            raise OggError('granule must be None or a non-negative signed 64-bit integer')
        if budget is not None:
            if not _is_uint(budget, 32) or budget > READ_BUDGET_MAX:
                raise OggError('read_budget must be None or between 0 and 2 MiB')
        serials.add(serial)
        if len(serials) > EXCHANGE_STREAM_LIMIT:
            raise OggError('an exchange volume holds at most 4 streams')
        ordinal = ordinals.get(serial, 0)
        ordinals[serial] = ordinal + 1
        total_payload += len(data)
        if total_payload > EXCHANGE_PAYLOAD_LIMIT:
            raise OggError('total packet payload exceeds 1 MiB')
        ticketed = budget is not None
        if ticketed:
            tickets += 1
            if tickets > TICKET_LIMIT:
                raise OggError('at most 4 packets may be ticketed per volume')
        prepared.append(_ExchangePacket(serial, ordinal, data, granule, budget, ticketed))
    return prepared


def _plan_layout(packets, page_bytes, page_limit):
    """Return a list of pages; each page is a list of (packet index, segment count, completes)."""
    n = len(packets)
    lengths = [len(packet.data) for packet in packets]
    serial_of = [packet.serial for packet in packets]
    stream_ids = sorted({packet.serial for packet in packets})
    # For every stream, the global packet indices belonging to it, in order.
    members = {sid: [index for index in range(n) if serial_of[index] == sid]
               for sid in stream_ids}
    dead = set()

    def fill_stream(sid, position, carry):
        """Enumerate legal pages for one stream starting at its member position."""
        indices = members[sid]
        options = []

        def extend(pos, current_carry, nseg, size, placements):
            if pos >= len(indices):
                return
            j = indices[pos]
            remaining = lengths[j] - current_carry
            if remaining == 0:
                # Empty packet, or a continued packet ending exactly on a 255-byte
                # boundary: the only lacing is a single zero terminator segment.
                if nseg >= 255 or size + 1 > page_bytes:
                    return
                zero_placements = placements + [(j, 1, True)]
                options.append((zero_placements, pos + 1, 0))
                if packets[j].granule is None:
                    extend(pos + 1, 0, nseg + 1, size + 1, zero_placements)
                return
            cap_segments = 255 - nseg
            cap_full = max(0, (page_bytes - size) // 256)
            full = min(remaining // 255, cap_segments, cap_full)
            left = remaining - full * 255
            terminator_cost = 1 if left == 0 else 1 + left
            can_terminate = nseg + full < 255 and size + full * 256 + terminator_cost <= page_bytes
            if not can_terminate:
                # Packet cannot finish here; flush after as many full segments as fit.
                if full:
                    options.append((placements + [(j, full, False)],
                                    pos, current_carry + full * 255))
                return
            new_nseg = nseg + full + 1
            new_size = size + full * 256 + terminator_cost
            new_placements = placements + [(j, full + 1, True)]
            # Flush immediately after completing packet j.
            options.append((new_placements, pos + 1, 0))
            # Optional earlier flushes at 255-byte segment boundaries (1 <= k < full),
            # which lets a granule-bearing packet be isolated on the next page.
            for k in range(1, full):
                options.append((placements + [(j, k, False)],
                                pos, current_carry + k * 255))
            # A granule-bearing packet may only be the last completion on its page,
            # otherwise its time stamp has nowhere to live in the Ogg header.
            if packets[j].granule is not None:
                return
            extend(pos + 1, 0, new_nseg, new_size, new_placements)

        extend(position, carry, 0, HEADER.size, [])
        # Deduplicate while preserving order.
        seen = set()
        unique = []
        for option in options:
            marker = (tuple(option[0]), option[1], option[2])
            if marker not in seen:
                seen.add(marker)
                unique.append(option)
        return unique

    def completed_frontier(state):
        # Smallest global packet index not yet fully completed. Pages may place
        # later same-stream segments (a non-terminating split) beyond it, but any
        # packet a page completes must be the current frontier so the sequential
        # reader observes packets in the input's completion order.
        completed = set()
        for stream_pos, sid in enumerate(stream_ids):
            pos, _carry = state[stream_pos]
            for member_position in range(pos):
                completed.add(members[sid][member_position])
        frontier = 0
        while frontier in completed:
            frontier += 1
        return frontier

    def solve(state, pages_used, started):
        # state: tuple of (position, carry) per stream; position indexes members[sid].
        if all(pos == len(members[sid]) and carry == 0
               for sid, (pos, carry) in zip(stream_ids, state)):
            return []
        key = (state, pages_used, started)
        if key in dead:
            return None
        if pages_used >= page_limit:
            dead.add(key)
            return None
        frontier = completed_frontier(state)
        for stream_pos, sid in enumerate(stream_ids):
            pos, carry = state[stream_pos]
            if pos == len(members[sid]) and carry == 0:
                continue
            # A stream's first page must be its BOS page, so a fresh stream may
            # only begin at its first packet with nothing carried in.
            if sid not in started and (pos != 0 or carry != 0):
                continue
            # The page must start at the completion frontier; later same-stream
            # packets may still ride along as non-terminating segments.
            if members[sid][pos] != frontier:
                continue
            choices = sorted(fill_stream(sid, pos, carry),
                             key=lambda option: option[0][-1][2], reverse=True)
            for placements, next_pos, next_carry in choices:
                next_state = list(state)
                if next_carry:
                    # Non-terminating split: completed packets on this page still
                    # advance the stream cursor; only the final packet stays open.
                    last_open_global = placements[-1][0]
                    open_position = members[sid].index(last_open_global)
                    next_state[stream_pos] = (open_position, next_carry)
                else:
                    next_state[stream_pos] = (next_pos, 0)
                tail = solve(tuple(next_state), pages_used + 1, started | {sid})
                if tail is not None:
                    return [placements] + tail
        dead.add(key)
        return None

    initial_state = tuple((0, 0) for _ in stream_ids)
    plan = solve(initial_state, 0, frozenset())
    if plan is None:
        raise OggError('no page layout satisfies the page size and page count limits')
    return plan


def _render_volume(packets, plan):
    """Render pages and locate every packet's payload bytes inside the blob."""
    blob = bytearray()
    sequences = {}
    started = set()
    carried = {}
    pending_serials = set()
    ranges = [[] for _ in packets]  # (blob offset, length) per packet
    page_sizes = []

    for placements in plan:
        first = placements[0][0]
        sid = packets[first].serial
        flags = CONTINUED if sid in pending_serials else 0
        if sid not in started:
            flags |= BOS
            started.add(sid)
        lacing = []
        payload = bytearray()
        # (packet index, payload offset within this page, payload length)
        payload_runs = []
        last_completed = None
        for index, segment_count, completes in placements:
            packet = packets[index]
            already = carried.get(index, 0)
            if not completes:
                lacing.extend(b'\xff' * segment_count)
                chunk = segment_count * 255
                payload_runs.append((index, len(payload), chunk))
                payload.extend(packet.data[already:already + chunk])
                carried[index] = already + chunk
                pending_serials.add(sid)
                continue
            full = segment_count - 1
            terminator = len(packet.data) - already - full * 255
            if full:
                lacing.extend(b'\xff' * full)
                chunk = full * 255
                payload_runs.append((index, len(payload), chunk))
                payload.extend(packet.data[already:already + chunk])
            lacing.append(terminator)
            if terminator:
                payload_runs.append((index, len(payload), terminator))
                payload.extend(packet.data[already + full * 255:])
            carried.pop(index, None)
            pending_serials.discard(sid)
            last_completed = index
        if last_completed is not None and last_index_of(packets, sid) == last_completed:
            flags |= EOS
        granule = -1
        if last_completed is not None and packets[last_completed].granule is not None:
            granule = packets[last_completed].granule
        sequence = sequences.get(sid, 0)
        sequences[sid] = sequence + 1
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, sid, sequence, 0, len(lacing)))
        page.extend(lacing)
        header_and_lacing = len(page)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        payload_base = len(blob) + header_and_lacing
        for index, page_offset, length in payload_runs:
            if length:
                ranges[index].append((payload_base + page_offset, length))
        blob.extend(page)
        page_sizes.append(len(page))

    merged_ranges = []
    for packet_runs in ranges:
        merged = []
        for offset, length in packet_runs:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                previous_off, previous_len = merged[-1]
                merged[-1] = (previous_off, previous_len + length)
            else:
                merged.append((offset, length))
        merged_ranges.append(merged)
    return bytes(blob), page_sizes, merged_ranges


def last_index_of(packets, serial):
    for index in range(len(packets) - 1, -1, -1):
        if packets[index].serial == serial:
            return index
    raise OggError('internal layout error')


def _ticket_request_plan(ranges, budget):
    """Pick at most two byte ranges whose total request size fits the budget.

    ``ranges`` are the packet's payload runs as (blob offset, length). Runs that
    are adjacent in the blob have already been merged; separate runs are disjoint
    and may have page headers between them, so a single read may only cover runs
    that are truly contiguous. We group contiguous runs into at most two requests.
    """
    if not ranges:
        return [] if budget >= 0 else None

    # First, collapse any runs that happen to be byte-adjacent into one request.
    groups = []
    for offset, length in ranges:
        if groups and groups[-1][0] + groups[-1][1] == offset:
            previous_off, previous_len = groups[-1]
            groups[-1] = (previous_off, previous_len + length)
        else:
            groups.append((offset, length))

    total_data = sum(length for _, length in groups)

    def span(start, end):
        return groups[start][0], groups[end][0] + groups[end][1] - groups[start][0]

    candidates = []
    if len(groups) <= MAX_FETCH_RANGES:
        # One request per contiguous group: reads exactly the payload bytes.
        candidates.append((total_data, list(groups)))
    if len(groups) == 1:
        candidates.append((groups[0][1], [groups[0]]))
    else:
        # Two spanning requests are only valid when each span is itself
        # contiguous, i.e. covers adjacent groups with nothing between them.
        for split in range(1, len(groups)):
            left_adjacent = all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                for k in range(0, split - 1))
            right_adjacent = all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                 for k in range(split, len(groups) - 1))
            if not left_adjacent or not right_adjacent:
                continue
            left = span(0, split - 1)
            right = span(split, len(groups) - 1)
            candidates.append((left[1] + right[1], [left, right]))
        # A single whole-packet span is valid only if every run is contiguous.
        if len(groups) > 1 and all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                   for k in range(len(groups) - 1)):
            whole = span(0, len(groups) - 1)
            candidates.append((whole[1], [whole]))

    candidates.sort(key=lambda item: item[0])
    for size, plan in candidates:
        if size <= budget and len(plan) <= MAX_FETCH_RANGES:
            return plan
    return None


def _encode_catalog(packets, blob, ranges, ticket_plans):
    catalog = bytearray()
    catalog.extend(CATALOG_MAGIC)
    catalog.append(CATALOG_VERSION)
    catalog.append(len(packets))
    catalog.append(len(ticket_plans))
    catalog.append(0)
    catalog.extend(struct.pack('<I', len(blob)))
    for index, packet in enumerate(packets):
        if not ranges[index]:
            offset, length = 0, 0
        else:
            offset = ranges[index][0][0]
            length = sum(run_length for _, run_length in ranges[index])
        granule = -1 if packet.granule is None else packet.granule
        catalog.extend(struct.pack('<IIIIIqI', packet.serial, packet.ordinal, offset, length,
                                  0, granule, zlib.crc32(packet.data) & UINT32_MAX))
    for index, plan in ticket_plans:
        if len(plan) > MAX_FETCH_RANGES:
            raise OggError('internal catalog error')
        catalog.append(index)
        catalog.append(len(plan))
        catalog.extend(b'\0\0')
        for offset, size in plan:
            catalog.extend(struct.pack('<II', offset, size))
    if len(catalog) > CATALOG_LIMIT:
        raise OggError('catalog exceeds 16 KiB')
    return bytes(catalog)


def _parse_catalog(catalog):
    if not isinstance(catalog, (bytes, bytearray, memoryview)):
        raise OggError('catalog must be bytes')
    catalog = bytes(catalog)
    if len(catalog) < 8 or catalog[:4] != CATALOG_MAGIC:
        raise OggError('bad exchange catalog magic')
    version, n_packets, n_tickets, flags = catalog[4], catalog[5], catalog[6], catalog[7]
    if version != CATALOG_VERSION or flags != 0 or n_packets == 0:
        raise OggError('unsupported exchange catalog')
    pos = 8
    blob_len = struct.unpack_from('<I', catalog, pos)[0]
    pos += 4
    entries = []
    seen = set()
    for _ in range(n_packets):
        if pos + 32 > len(catalog):
            raise OggError('truncated exchange catalog')
        serial, ordinal, offset, length, _reserved, granule, crc = struct.unpack_from('<IIIIIqI', catalog, pos)
        pos += 32
        if _reserved != 0 or (serial, ordinal) in seen:
            raise OggError('invalid exchange catalog entry')
        if offset + length > blob_len:
            raise OggError('catalog location outside the volume')
        seen.add((serial, ordinal))
        entries.append({'serial': serial, 'ordinal': ordinal, 'offset': offset,
                        'length': length, 'granule': granule, 'crc': crc})
    tickets = {}
    for _ in range(n_tickets):
        if pos + 4 > len(catalog):
            raise OggError('truncated exchange catalog ticket')
        packet_index, n_ranges = catalog[pos], catalog[pos + 1]
        pos += 4
        if packet_index >= n_packets or n_ranges > MAX_FETCH_RANGES:
            raise OggError('invalid exchange catalog ticket')
        plan = []
        previous_end = 0
        for _ in range(n_ranges):
            if pos + 8 > len(catalog):
                raise OggError('truncated exchange catalog range')
            offset, size = struct.unpack_from('<II', catalog, pos)
            pos += 8
            if size == 0 or offset + size > blob_len:
                raise OggError('catalog range outside the volume')
            if plan and offset < previous_end:
                raise OggError('catalog ranges overlap or are unsorted')
            previous_end = offset + size
            plan.append((offset, size))
        if packet_index in tickets:
            raise OggError('duplicate exchange ticket')
        tickets[packet_index] = plan
    if pos != len(catalog):
        raise OggError('trailing bytes in exchange catalog')
    return blob_len, entries, tickets


def build_exchange(records, *, page_bytes, page_limit):
    """Build a sequentially readable Ogg volume and a random-access packet catalog."""
    packets_ready = _validate_records(records, page_bytes, page_limit)
    plan = _plan_layout(packets_ready, page_bytes, page_limit)
    blob, page_sizes, ranges = _render_volume(packets_ready, plan)
    if len(page_sizes) > page_limit or any(size > page_bytes for size in page_sizes):
        raise OggError('layout violates the exchange page quotas')

    ticket_plans = []
    for index, packet in enumerate(packets_ready):
        if not packet.ticketed:
            continue
        plan_ranges = _ticket_request_plan(ranges[index], packet.budget)
        if plan_ranges is None:
            raise OggError('a ticketed packet cannot be fetched within its read budget')
        ticket_plans.append((index, plan_ranges))

    # The sequential reader must recover exactly the submitted packets.
    recovered = list(packets(BytesIO(blob)))
    if len(recovered) != len(packets_ready):
        raise OggError('internal layout error')
    for observed, expected in zip(recovered, packets_ready):
        if (observed.serial != expected.serial or observed.data != expected.data
                or observed.granule != expected.granule):
            raise OggError('internal layout error')

    catalog = _encode_catalog(packets_ready, blob, ranges, ticket_plans)
    return blob, catalog


def fetch_exchange(catalog, read_at, serial, ordinal):
    """Return the bytes of one ticketed packet, located and verified via the catalog."""
    if not callable(read_at) or not _is_uint(serial, 32) or not _is_uint(ordinal, 32):
        raise OggError('invalid fetch_exchange arguments')
    _blob_len, entries, tickets = _parse_catalog(catalog)
    packet_index = None
    for index, entry in enumerate(entries):
        if entry['serial'] == serial and entry['ordinal'] == ordinal:
            packet_index = index
            break
    if packet_index is None or packet_index not in tickets:
        raise OggError('no ticket for the requested packet')

    request_plan = tickets[packet_index]
    chunks = []
    for offset, size in request_plan:
        try:
            chunk = read_at(offset, size)
        except OSError as error:
            raise OggError('volume range is not readable') from error
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise OggError('read_at must return bytes')
        chunk = bytes(chunk)
        if len(chunk) != size:
            raise OggError('short read for ticketed packet')
        chunks.append(chunk)
    data = b''.join(chunks)
    entry = entries[packet_index]
    if len(data) != entry['length'] or (zlib.crc32(data) & UINT32_MAX) != entry['crc']:
        raise OggError('fetched packet does not match the catalog')
    return data


# ---------------------------------------------------------------------------
# Ogg Opus listening clips (ogg.clip_opus)
# ---------------------------------------------------------------------------

OPUS_RATE = 48000
CLIP_VOLUME_LIMIT = 32 << 20
CLIP_PAGE_LIMIT = 4096
OPUS_TAGS_LIMIT = 64 << 10
OPUS_AUDIO_PACKET_LIMIT = 4096
CLIP_WINDOW_LIMIT = 8
OPUS_PREROLL_SAMPLES = 3840
OPUS_HEAD_MAGIC = b'OpusHead'
OPUS_TAGS_MAGIC = b'OpusTags'

# Samples per frame at 48 kHz indexed by the five-bit TOC configuration
# (RFC 6716 Table 2).  The configuration index's low two bits select the
# frame duration inside each mode/bandwidth group.
_OPUS_FRAME_SAMPLES = (
    480, 960, 1920, 2880,          # 0..3   SILK NB    10/20/40/60 ms
    480, 960, 1920, 2880,          # 4..7   SILK MB
    480, 960, 1920, 2880,          # 8..11  SILK WB
    480, 960,                       # 12..13 Hybrid SWB 10/20 ms
    480, 960,                       # 14..15 Hybrid FB  10/20 ms
    120, 240, 480, 960,            # 16..19 CELT NB    2.5/5/10/20 ms
    120, 240, 480, 960,            # 20..23 CELT WB
    120, 240, 480, 960,            # 24..27 CELT SWB
    120, 240, 480, 960,            # 28..31 CELT FB
)


def _opus_packet_duration(packet):
    """Decode only the TOC of an Opus packet and return its 48 kHz samples."""
    if len(packet) < 1:
        raise OggError('empty Opus audio packet')
    per_frame = _OPUS_FRAME_SAMPLES[packet[0] >> 3]
    code = packet[0] & 3
    if code == 0:
        frames = 1
    elif code in (1, 2):
        frames = 2
    else:
        if len(packet) < 2:
            raise OggError('truncated Opus multi-frame packet')
        # RFC 6716 numbers bit 0 as the most significant bit, so the frame
        # count M in bits 2..7 is the low six bits of the second byte.
        frames = packet[1] & 0x3F
        if frames == 0:
            raise OggError('Opus multi-frame packet declares zero frames')
    duration = per_frame * frames
    if duration > OPUS_RATE * 120 // 1000:  # packets are at most 120 ms
        raise OggError('Opus packet duration exceeds the 120 ms limit')
    return duration


class _ArchiveReader:
    """Positional ``read_at`` adapter with exact-fill and error translation."""

    def __init__(self, read_at):
        if not callable(read_at):
            raise OggError('read_at must be callable')
        self.read_at = read_at

    def exact(self, offset, size):
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise OggError('invalid archive read offset')
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise OggError('invalid archive read size')
        if size == 0:
            return b''
        result = bytearray()
        position = offset
        remaining = size
        while remaining:
            try:
                chunk = self.read_at(position, remaining)
            except OSError as error:
                raise OggError('archive read failed') from error
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise OggError('read_at must return bytes')
            chunk = bytes(chunk)
            if not chunk:
                raise OggError('short read from archive')
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            result.extend(chunk)
            taken = len(chunk)
            position += taken
            remaining -= taken
        return bytes(result)


class _OpusVolume:
    """Compact validation index: no audio payload bytes are retained."""

    __slots__ = ('serial', 'head', 'pre_skip', 'tags', 'eos_granule',
                 'bounds', 'crcs', 'run_start', 'run_off', 'run_len',
                 'pages', 'audio_count')

    def __init__(self):
        self.serial = None
        self.head = None
        self.pre_skip = None
        self.tags = None
        self.eos_granule = None
        # bounds[k] is the decoded start sample of audio packet k; the final
        # appended value is the total decoded sample count D.
        self.bounds = array('Q')
        self.crcs = array('I')       # CRC-32 of each complete audio packet
        self.run_start = array('I')  # first run index of packet k (+sentinel)
        self.run_off = array('I')     # absolute archive offset of a payload run
        self.run_len = array('I')     # length of that run
        self.pages = 0
        self.audio_count = 0


def _parse_opus_head(packet):
    # Family 0 ID header is exactly 19 octets: magic(8), version(1),
    # channels(1), pre-skip u16@10, input rate u32@12, output gain u16@16,
    # mapping family u8@18 (RFC 7845 Figure 2).
    if len(packet) != 19 or packet[:8] != OPUS_HEAD_MAGIC:
        raise OggError('invalid OpusHead packet')
    if packet[8] != 1:
        raise OggError('unsupported OpusHead version')
    if packet[9] not in (1, 2):
        raise OggError('OpusHead must declare one or two channels')
    pre_skip = struct.unpack_from('<H', packet, 10)[0]
    if packet[18] != 0:
        raise OggError('only Opus channel mapping family 0 is supported')
    return pre_skip


def _parse_opus_tags(packet):
    if len(packet) > OPUS_TAGS_LIMIT:
        raise OggError('OpusTags exceeds the 64 KiB limit')
    if len(packet) < 16 or packet[:8] != OPUS_TAGS_MAGIC:
        raise OggError('invalid OpusTags packet')
    pos = 8
    vendor_length = struct.unpack_from('<I', packet, pos)[0]
    pos += 4
    if vendor_length > len(packet) - pos:
        raise OggError('truncated OpusTags vendor string')
    pos += vendor_length
    if pos + 4 > len(packet):
        raise OggError('truncated OpusTags comment count')
    comment_count = struct.unpack_from('<I', packet, pos)[0]
    pos += 4
    for _ in range(comment_count):
        if pos + 4 > len(packet):
            raise OggError('truncated OpusTags comment')
        comment_length = struct.unpack_from('<I', packet, pos)[0]
        pos += 4
        if comment_length > len(packet) - pos:
            raise OggError('truncated OpusTags comment value')
        pos += comment_length
    # Some muxers (notably libopusenc) append zero padding to the comment
    # packet; tolerate only all-zero trailing octets, reject other trailing
    # bytes as a malformed header.
    if any(packet[pos:]):
        raise OggError('trailing bytes in OpusTags')


def _scan_opus_volume(reader, length, *, max_pages=CLIP_PAGE_LIMIT, check_crc=True):
    """Validate a complete Ogg Opus recording through ``read_at``.

    Pages are CRC-checked, the two header packets and every audio packet are
    structurally checked, and every granule position is reconciled with the
    TOC-derived packet durations.  The returned index locates every audio
    packet and records its CRC without keeping its bytes.  ``check_crc=False``
    is used for the cheap post-render timing gate on pages this module itself
    just checksummed while writing.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise OggError('length must be a positive integer')
    if length > CLIP_VOLUME_LIMIT:
        raise OggError('recording exceeds the 32 MiB volume limit')

    volume = _OpusVolume()
    pos = 0
    page_index = 0
    sequence_next = 0
    eos_seen = False
    cum_samples = 0

    # State for reassembling one packet that may span several pages.
    pending = bytearray()
    pending_crc = 0
    pending_runs = []  # mutable [absolute_offset, length] runs for the open packet

    while pos < length:
        if max_pages is not None and page_index >= max_pages:
            raise OggError('recording exceeds the 4096 page limit')

        page_pos = pos
        raw = reader.exact(page_pos, HEADER.size)
        magic, version, flags, granule, serial, sequence, expected_crc, segment_count = HEADER.unpack(raw)
        if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
            raise OggError('invalid Ogg page header')

        lacing = reader.exact(page_pos + HEADER.size, segment_count)
        payload_length = sum(lacing)
        payload = reader.exact(page_pos + HEADER.size + segment_count, payload_length)
        page_size = HEADER.size + segment_count + payload_length
        if check_crc and checksum(raw[:22] + b'\0' * 4 + raw[26:] + lacing + payload) != expected_crc:
            raise OggError('Ogg page checksum mismatch')

        if page_index == 0:
            if not (flags & BOS):
                raise OggError('the first Ogg page must carry BOS')
            volume.serial = serial
        elif (flags & BOS) or serial != volume.serial:
            raise OggError('the recording must be a single Opus logical stream')
        if sequence != sequence_next:
            raise OggError('Ogg page sequence number mismatch')
        sequence_next = (sequence_next + 1) & 0xFFFFFFFF
        page_index += 1
        volume.pages = page_index
        pos = page_pos + page_size

        if bool(flags & CONTINUED) != bool(pending):
            raise OggError('Ogg continuation flag does not match the open packet')

        payload_base = page_pos + HEADER.size + segment_count
        payload_cursor = 0
        completions_on_page = 0
        last_audio_end = None

        for segment_length in lacing:
            if payload_cursor + segment_length > len(payload):
                raise OggError('Ogg lacing segment exceeds its page payload')
            chunk_offset = payload_base + payload_cursor
            chunk = payload[payload_cursor:payload_cursor + segment_length]
            payload_cursor += segment_length

            pending.extend(chunk)
            pending_crc = zlib.crc32(chunk, pending_crc)
            # Enforce the profile packet caps while reassembling so a malformed
            # split packet cannot grow a large Python buffer before completion.
            if volume.head is None:
                packet_cap = 19  # family-0 OpusHead is exactly 19 octets
            elif volume.tags is None:
                packet_cap = OPUS_TAGS_LIMIT
            else:
                packet_cap = OPUS_AUDIO_PACKET_LIMIT
            if len(pending) > packet_cap:
                if volume.head is None:
                    raise OggError('invalid OpusHead packet size')
                if volume.tags is None:
                    raise OggError('OpusTags exceeds the 64 KiB limit')
                raise OggError('an Opus audio packet exceeds 4096 bytes')
            if pending_runs and pending_runs[-1][0] + pending_runs[-1][1] == chunk_offset:
                pending_runs[-1][1] += segment_length
            else:
                pending_runs.append([chunk_offset, segment_length])

            if segment_length == 255:
                # A 255 segment never terminates the packet.
                continue

            packet = bytes(pending)
            packet_crc = pending_crc
            runs = pending_runs
            pending = bytearray()
            pending_crc = 0
            pending_runs = []
            completions_on_page += 1

            if volume.head is None:
                volume.pre_skip = _parse_opus_head(packet)
                volume.head = packet
            elif volume.tags is None:
                _parse_opus_tags(packet)
                volume.tags = packet
            else:
                if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
                    raise OggError('an Opus audio packet exceeds 4096 bytes')
                duration = _opus_packet_duration(packet)
                k = volume.audio_count
                volume.bounds.append(cum_samples)
                volume.crcs.append(packet_crc & UINT32_MAX)
                volume.run_start.append(len(volume.run_off))
                for run_offset, run_length in runs:
                    if run_offset > UINT32_MAX or run_length > UINT32_MAX:
                        raise OggError('packet location exceeds the supported range')
                    volume.run_off.append(run_offset)
                    volume.run_len.append(run_length)
                cum_samples += duration
                volume.audio_count += 1
                last_audio_end = cum_samples

        if payload_cursor != payload_length:
            raise OggError('Ogg payload does not match its lacing table')
        if flags & EOS and pending:
            raise OggError('EOS page ends with a partial packet')

        if completions_on_page == 0:
            if granule != -1:
                raise OggError('a page completing no packet must use granule -1')
        elif last_audio_end is not None:
            if flags & EOS:
                if granule < 0:
                    raise OggError('invalid EOS granule position')
                total_decoded = cum_samples
                last_packet_duration = total_decoded - volume.bounds[-1]
                end_trim = total_decoded - granule
                if end_trim < 0 or end_trim > last_packet_duration:
                    raise OggError('EOS granule contradicts the final audio packet duration')
                if granule < volume.pre_skip:
                    raise OggError('EOS granule is before the Opus pre-skip')
                volume.eos_granule = granule
            elif granule != last_audio_end:
                raise OggError('non-final page granule contradicts its packet durations')
        elif granule != 0:
            # The page completes only OpusHead/OpusTags; RFC 7845 requires 0.
            raise OggError('Opus header page granule must be zero')

        if flags & EOS:
            eos_seen = True
            break

    if not eos_seen:
        raise OggError('recording has no end-of-stream page')
    if volume.head is None or volume.tags is None:
        raise OggError('recording is missing an OpusHead or OpusTags packet')
    if volume.audio_count == 0 or volume.eos_granule is None:
        raise OggError('recording contains no complete Opus audio')
    if pos != length:
        raise OggError('bytes remain after the EOS page')

    volume.bounds.append(cum_samples)
    volume.run_start.append(len(volume.run_off))
    return volume


def _lacing_segments(packet_length):
    """Lacing segment lengths for one complete packet (Ogg segment rules)."""
    segments = []
    while packet_length >= 255:
        segments.append(255)
        packet_length -= 255
    segments.append(packet_length)
    return segments


class _ClipWriter:
    """Streams one output Ogg Opus clip to disk with exact clip timestamps."""

    def __init__(self, path, serial, head, clip_pre_skip):
        self.fh = open(path, 'wb')
        self.serial = serial
        self.sequence = 0
        self.lacing = []
        self.payload = bytearray()
        self.clip_samples = 0
        try:
            clip_head = bytearray(head)
            struct.pack_into('<H', clip_head, 10, clip_pre_skip)
            clip_head = bytes(clip_head)
            self._write_page(BOS, 0, _lacing_segments(len(clip_head)), clip_head)
        except BaseException:
            self.fh.close()
            raise

    def _write_page(self, flags, granule, lacing, payload):
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, self.serial,
                                     self.sequence, 0, len(lacing)))
        page.extend(lacing)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        self.fh.write(page)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF

    def write_tags(self, tags):
        segments = _lacing_segments(len(tags))
        cursor = 0
        first_page = True
        while segments:
            chunk = segments[:255]
            segments = segments[255:]
            chunk_payload = sum(chunk)
            payload = tags[cursor:cursor + chunk_payload]
            cursor += chunk_payload
            continues = bool(segments)
            if first_page:
                flags = 0
                first_page = False
            else:
                flags = CONTINUED
            # A page that only carries a not-yet-completed header packet has
            # no granule; the page completing OpusTags carries granule zero.
            self._write_page(flags, -1 if continues else 0, chunk, payload)

    def add_audio_packet(self, packet, duration):
        segments = _lacing_segments(len(packet))
        if len(self.lacing) + len(segments) > 255:
            self._flush_page(False, self.clip_samples)
        self.lacing.extend(segments)
        self.payload.extend(packet)
        self.clip_samples += duration

    def finish(self, eos_granule):
        self._flush_page(True, eos_granule)
        self.fh.close()

    def close(self):
        if not self.fh.closed:
            self.fh.close()

    def _flush_page(self, eos, granule):
        self._write_page(EOS if eos else 0, granule, self.lacing, bytes(self.payload))
        self.lacing = []
        self.payload = bytearray()


def _read_indexed_packet(volume, reader, packet_index):
    """Read one validated packet's runs back and confirm the validated CRC."""
    parts = []
    first_run = volume.run_start[packet_index]
    last_run = volume.run_start[packet_index + 1]
    for run_index in range(first_run, last_run):
        parts.append(reader.exact(volume.run_off[run_index], volume.run_len[run_index]))
    packet = b''.join(parts)
    if (zlib.crc32(packet) & UINT32_MAX) != volume.crcs[packet_index]:
        raise OggError('read-back packet bytes disagree with the validated recording')
    return packet


def _validate_windows(windows):
    if not isinstance(windows, (list, tuple)) or not (1 <= len(windows) <= CLIP_WINDOW_LIMIT):
        raise OggError('windows must contain between 1 and 8 intervals')
    normalized = []
    for window in windows:
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise OggError('each window must be an integer [start, end) pair')
        start, end = window
        if isinstance(start, bool) or isinstance(end, bool):
            raise OggError('window endpoints must be integers')
        if not isinstance(start, int) or not isinstance(end, int):
            raise OggError('window endpoints must be integers')
        if start < 0 or end <= start:
            raise OggError('window must satisfy 0 <= start < end')
        normalized.append((start, end))
    return normalized


def _prepare_destination(destination):
    if isinstance(destination, os.PathLike):
        destination = os.fspath(destination)
    if not isinstance(destination, str) or not destination:
        raise OggError('destination must be a directory path')
    if os.path.lexists(destination):
        raise OggError('destination already exists and must not be overwritten')
    parent = os.path.dirname(destination) or '.'
    if not os.path.isdir(parent):
        raise OggError('destination parent directory does not exist')
    return destination, parent


def _verify_rendered_clip(path, expected_pre_skip, expected_eos):
    """Lightweight contract/timing gate for a clip this module just wrote.

    Pages were checksummed while writing, so CRCs are not recomputed here;
    the stream is re-parsed to confirm framing, header values and granule
    rules, and that the clip carries exactly the planned pre-skip/EOS pair.
    No per-packet index is retained, keeping the gate's memory bounded.
    """
    size = os.path.getsize(path)
    handle = open(path, 'rb')

    def file_read_at(offset, read_size):
        handle.seek(offset)
        return handle.read(read_size)

    try:
        reader = _ArchiveReader(file_read_at)
        pos = 0
        sequence_next = 0
        serial = None
        completed_packets = 0
        pending = bytearray()
        cum_samples = 0
        last_packet_duration = None
        observed_pre_skip = None
        observed_eos = None

        while pos < size:
            raw = reader.exact(pos, HEADER.size)
            magic, version, flags, granule, sid, sequence, _crc, segment_count = HEADER.unpack(raw)
            if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
                raise OggError('rendered clip has an invalid Ogg page header')
            lacing = reader.exact(pos + HEADER.size, segment_count)
            payload_length = sum(lacing)
            payload = reader.exact(pos + HEADER.size + segment_count, payload_length)
            pos += HEADER.size + segment_count + payload_length

            if serial is None:
                if not (flags & BOS):
                    raise OggError('rendered clip must start with BOS')
                serial = sid
            elif (flags & BOS) or sid != serial:
                raise OggError('rendered clip must be a single logical stream')
            if sequence != sequence_next:
                raise OggError('rendered clip has a sequence mismatch')
            sequence_next = (sequence_next + 1) & 0xFFFFFFFF

            if bool(flags & CONTINUED) != bool(pending):
                raise OggError('rendered clip has a continuation mismatch')

            cursor = 0
            completions = 0
            last_audio_end = None
            for segment_length in lacing:
                pending.extend(payload[cursor:cursor + segment_length])
                cursor += segment_length
                if segment_length == 255:
                    continue
                packet = bytes(pending)
                pending = bytearray()
                completions += 1
                if completed_packets == 0:
                    observed_pre_skip = _parse_opus_head(packet)
                    if observed_pre_skip != expected_pre_skip:
                        raise OggError('rendered clip pre-skip does not match its plan')
                elif completed_packets == 1:
                    _parse_opus_tags(packet)
                else:
                    if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
                        raise OggError('rendered clip contains an oversized audio packet')
                    duration = _opus_packet_duration(packet)
                    cum_samples += duration
                    last_packet_duration = duration
                    last_audio_end = cum_samples
                completed_packets += 1

            if flags & EOS and pending:
                raise OggError('rendered clip ends with a partial packet')

            if completions == 0:
                if granule != -1:
                    raise OggError('rendered clip page without a packet needs granule -1')
            elif last_audio_end is not None:
                if flags & EOS:
                    if granule < 0 or last_packet_duration is None:
                        raise OggError('rendered clip has an invalid EOS granule')
                    trim = cum_samples - granule
                    if trim < 0 or trim > last_packet_duration:
                        raise OggError('rendered clip EOS trims beyond its last packet')
                    if granule < observed_pre_skip:
                        raise OggError('rendered clip EOS precedes its pre-skip')
                    observed_eos = granule
                elif granule != last_audio_end:
                    raise OggError('rendered clip granule contradicts its packet durations')
            elif granule != 0:
                raise OggError('rendered clip header page granule must be zero')

            if flags & EOS:
                break

        if observed_eos != expected_eos:
            raise OggError('rendered clip EOS granule does not match its plan')
        if pos != size or completed_packets < 3:
            raise OggError('rendered clip is incomplete')
    finally:
        handle.close()


def clip_opus(read_at, length, windows, destination):
    """Cut 1..8 sample-accurate Opus listening clips from one Ogg Opus volume.

    The whole source recording is validated first.  All clips are rendered
    into a private staging directory and individually re-checked; the
    destination directory appears atomically only after every clip passes.
    Any failure raises :class:`OggError` and leaves no destination behind.
    """
    staging = None
    writers = []
    try:
        windows = _validate_windows(windows)
        destination, parent = _prepare_destination(destination)
        reader = _ArchiveReader(read_at)

        # Pass 1: validate every page/header/packet/timestamp and build the index.
        volume = _scan_opus_volume(reader, length)
        audible_end = volume.eos_granule - volume.pre_skip
        if audible_end <= 0:
            raise OggError('recording has no audible samples')

        # Map every window to a contiguous run of complete source audio
        # packets and to the exact pre-skip/EOS timestamps the clip carries.
        plans = []
        needed = bytearray(volume.audio_count)
        for start, end in windows:
            target_start = volume.pre_skip + start
            target_end = volume.pre_skip + end
            if end > audible_end:
                raise OggError('window lies outside the recording audible range')

            # Packet containing the interval's last sample (target_end - 1):
            # the last packet whose decoded start is strictly below target_end.
            end_packet = bisect_left(volume.bounds, target_end) - 1

            # Carry at least 3840 decoded samples of pre-roll before the interval;
            # when the source has less history, begin at its first audio packet.
            back = target_start - OPUS_PREROLL_SAMPLES
            if back <= 0:
                start_packet = 0
            else:
                start_packet = bisect_right(volume.bounds, back) - 1

            if (start_packet < 0 or end_packet < start_packet
                    or end_packet >= volume.audio_count):
                raise OggError('window cannot be mapped onto the recording packets')

            clip_pre_skip = target_start - volume.bounds[start_packet]
            clip_eos_granule = target_end - volume.bounds[start_packet]
            plans.append((start_packet, end_packet, clip_pre_skip, clip_eos_granule))
            for packet_index in range(start_packet, end_packet + 1):
                needed[packet_index] = 1

        staging = tempfile.mkdtemp(prefix='.' + os.path.basename(destination) + '.clip-',
                                   dir=parent)
        output_paths = []
        for index, (_start, _end, clip_pre_skip, _eos) in enumerate(plans):
            path = os.path.join(staging, f'{index + 1}.ogg')
            writer = _ClipWriter(path, volume.serial, volume.head, clip_pre_skip)
            writer.write_tags(volume.tags)
            writers.append(writer)
            output_paths.append(path)

        # Pass 2: read each union packet exactly once, confirm it against the
        # pass-1 CRC, and fan the same byte-identical packet into every clip
        # whose selection includes it (overlapping windows share packets).
        for packet_index in range(volume.audio_count):
            if not needed[packet_index]:
                continue
            packet = _read_indexed_packet(volume, reader, packet_index)
            duration = volume.bounds[packet_index + 1] - volume.bounds[packet_index]
            for clip_index, (start_packet, end_packet, _pp, _eos) in enumerate(plans):
                if start_packet <= packet_index <= end_packet:
                    writers[clip_index].add_audio_packet(packet, duration)

        for clip_index, (_s, _e, _pp, clip_eos) in enumerate(plans):
            writers[clip_index].finish(clip_eos)
        writers = []

        # Every rendered segment must independently satisfy the Opus contract
        # and carry exactly the requested audible interval.
        for path, plan in zip(output_paths, plans):
            _verify_rendered_clip(path, plan[2], plan[3])

        os.rename(staging, destination)
        staging = None
        return [os.path.join(destination, f'{index + 1}.ogg')
                for index in range(len(plans))]
    except OggError:
        for writer in writers:
            writer.close()
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    except Exception as error:
        for writer in writers:
            writer.close()
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise OggError('clip_opus failed while assembling clips') from error


# ---------------------------------------------------------------------------
# Ogg disk inbox (ogg.open_inbox)
#
# A durable directory-based exchange between one recorder process (which
# appends raw Ogg pages under a global commit index) and one transcription
# process (which peeks and acknowledges reassembled packets).  The committed
# state file is the single commit point: packet payload files are written
# before it is atomically replaced, and acknowledged payload files are removed
# afterwards, so the directory never retains acknowledged history and its
# regular-file footprint stays bounded by the unacknowledged backlog.
# ---------------------------------------------------------------------------

INBOX_MAGIC = b'OGIB'
INBOX_VERSION = 1
INBOX_STATE_NAME = 'state.bin'
INBOX_LOCK_NAME = 'inbox.lock'
INBOX_PACKETS_DIR = 'packets'
INBOX_STREAM_LIMIT = 2
INBOX_PAGE_LIMIT = 4096
_INBOX_STATE_HEADER = struct.Struct('<QQQqq')
_INBOX_STREAM_HEADER = struct.Struct('<IIBI')
_INBOX_DELIVERY_HEADER = struct.Struct('<QIIqII')


@dataclass(frozen=True)
class _DeliveryRecord:
    delivery: int
    serial: int
    page: int
    granule: int  # -1 means "no time stamp" (Packet.granule is None)
    length: int
    crc: int


@dataclass
class _InboxState:
    next_index: int = 0          # global append index expected next
    next_delivery: int = 0       # delivery number assigned to the next packet
    next_ack: int = 0            # delivery number of the earliest unacked packet
    last_ack: int = -1           # most recent successfully acked delivery
    last_index: int = -1         # most recent successfully committed append index
    last_page: bytes | None = None
    streams: dict = field(default_factory=dict)  # serial -> LogicalStream
    deliveries: list = field(default_factory=list)  # active, completion ordered


class _StateCursor:
    """Little-endian bounded reader for the inbox state file."""

    __slots__ = ('data', 'pos')

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, size):
        if size < 0 or self.pos + size > len(self.data):
            raise OggError('corrupt inbox state file')
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk

    def u8(self):
        return self.take(1)[0]

    def u16(self):
        return struct.unpack('<H', self.take(2))[0]

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]

    def i64(self):
        return struct.unpack('<q', self.take(8))[0]


def _encode_inbox_state(state):
    out = bytearray()
    out += INBOX_MAGIC
    out.append(INBOX_VERSION)
    out.append(0)  # flags
    out += _INBOX_STATE_HEADER.pack(state.next_index, state.next_delivery,
                                    state.next_ack, state.last_ack,
                                    state.last_index)
    last_page = state.last_page or b''
    out += struct.pack('<I', len(last_page))
    out += last_page
    out += struct.pack('<H', len(state.streams))
    for serial, stream in state.streams.items():
        pending = bytes(stream.pending)
        out += _INBOX_STREAM_HEADER.pack(serial, stream.sequence,
                                         1 if stream.ended else 0, len(pending))
        out += pending
    out += struct.pack('<I', len(state.deliveries))
    for record in state.deliveries:
        out += _INBOX_DELIVERY_HEADER.pack(record.delivery, record.serial,
                                           record.page, record.granule,
                                           record.length, record.crc)
    return bytes(out)


def _decode_inbox_state(data):
    if len(data) < 6 or data[:4] != INBOX_MAGIC:
        raise OggError('invalid inbox state file magic')
    cursor = _StateCursor(data)
    cursor.take(4)
    version = cursor.u8()
    flags = cursor.u8()
    if version != INBOX_VERSION or flags != 0:
        raise OggError('unsupported inbox state version')
    next_index, next_delivery, next_ack, last_ack, last_index = _INBOX_STATE_HEADER.unpack(
        cursor.take(_INBOX_STATE_HEADER.size))
    last_page_len = cursor.u32()
    if last_page_len > INBOX_PAGE_LIMIT * HEADER.size + 255 + (255 * 255):
        raise OggError('corrupt inbox state: last page too large')
    last_page = cursor.take(last_page_len) if last_page_len else None
    stream_count = cursor.u16()
    if stream_count > INBOX_STREAM_LIMIT:
        raise OggError('corrupt inbox state: too many streams')
    streams = {}
    for _ in range(stream_count):
        serial, sequence, ended, pending_len = _INBOX_STREAM_HEADER.unpack(
            cursor.take(_INBOX_STREAM_HEADER.size))
        pending = cursor.take(pending_len)
        streams[serial] = LogicalStream(sequence=sequence, ended=bool(ended),
                                        pending=bytearray(pending))
    delivery_count = cursor.u32()
    deliveries = []
    for _ in range(delivery_count):
        delivery, serial, page, granule, length, crc = _INBOX_DELIVERY_HEADER.unpack(
            cursor.take(_INBOX_DELIVERY_HEADER.size))
        deliveries.append(_DeliveryRecord(delivery, serial, page, granule, length, crc))
    if cursor.pos != len(data):
        raise OggError('trailing bytes in inbox state file')
    state = _InboxState(next_index=next_index, next_delivery=next_delivery,
                        next_ack=next_ack, last_ack=last_ack,
                        last_index=last_index, last_page=last_page,
                        streams=streams, deliveries=deliveries)
    if deliveries and deliveries[0].delivery != next_ack:
        raise OggError('corrupt inbox state: ack cursor mismatch')
    return state


def _load_inbox_state(directory):
    path = os.path.join(directory, INBOX_STATE_NAME)
    try:
        with open(path, 'rb') as handle:
            data = handle.read()
    except FileNotFoundError:
        return _InboxState()
    except OSError as error:
        raise OggError('cannot read inbox state') from error
    return _decode_inbox_state(data)


def _fsync_directory(directory):
    flags = os.O_RDONLY
    if hasattr(os, 'O_DIRECTORY'):
        flags |= os.O_DIRECTORY
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write(path, data):
    """Durably replace ``path`` with ``data`` via a same-directory temp file."""
    directory = os.path.dirname(path) or '.'
    descriptor, temporary = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.',
                                              suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _packet_path(directory, delivery):
    return os.path.join(directory, INBOX_PACKETS_DIR, f'd-{delivery}.pkt')


def _sweep_temporary_files(directory):
    """Remove leftover atomic-write temp files (a crashed writer leaves these)."""
    for base in (directory, os.path.join(directory, INBOX_PACKETS_DIR)):
        try:
            names = os.listdir(base)
        except FileNotFoundError:
            continue
        for name in names:
            if name.endswith('.tmp'):
                try:
                    os.unlink(os.path.join(base, name))
                except FileNotFoundError:
                    pass


def _garbage_collect_packets(directory, state):
    """Delete packet payload files no longer referenced by committed state.

    Acknowledged packets are removed from the active state before their file
    is unlinked; orphans from a crash between the state commit and the unlink
    (or between a packet write and the state commit) are reclaimed here.
    """
    packets_directory = os.path.join(directory, INBOX_PACKETS_DIR)
    try:
        names = os.listdir(packets_directory)
    except FileNotFoundError:
        return
    live = {record.delivery for record in state.deliveries}
    for name in names:
        if not (name.startswith('d-') and name.endswith('.pkt')):
            continue
        number = name[2:-4]
        if not number.isdigit() or int(number) in live:
            continue
        try:
            os.unlink(os.path.join(packets_directory, name))
        except FileNotFoundError:
            pass


def _parse_single_page(page):
    """Validate one exactly-sized raw Ogg page using the ``packets`` rules."""
    if len(page) < HEADER.size:
        raise OggError('truncated Ogg page header')
    raw_header = page[:HEADER.size]
    magic, version, flags, granule, serial, sequence, expected_crc, segment_count = \
        HEADER.unpack(raw_header)
    if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
        raise OggError('invalid Ogg page header')
    lacing_start = HEADER.size
    lacing = page[lacing_start:lacing_start + segment_count]
    if len(lacing) != segment_count:
        raise OggError('truncated Ogg lacing table')
    payload_length = sum(lacing)
    payload_start = lacing_start + segment_count
    payload_end = payload_start + payload_length
    payload = page[payload_start:payload_end]
    if len(payload) != payload_length:
        raise OggError('truncated Ogg page payload')
    if len(page) != payload_end:
        raise OggError('append accepts exactly one complete Ogg page')
    if checksum(raw_header[:22] + b'\0' * 4 + raw_header[26:] + lacing + payload) != expected_crc:
        raise OggError('Ogg page checksum mismatch')
    return flags, granule, serial, sequence, lacing, payload


class Inbox:
    """A durable multi-process Ogg page receiving box.

    Instances are bound to one directory and one role usage pattern; every
    operation reloads the committed state from disk and takes an advisory
    file lock, so a long-lived transcriber instance observes pages committed
    by a recorder process that exited and restarted.
    """

    def __init__(self, directory, lock_fd):
        self.directory = directory
        self._lock_fd = lock_fd
        self._thread_lock = threading.RLock()
        self._closed = False

    @contextmanager
    def _locked(self):
        if self._closed:
            raise OggError('inbox instance is closed')
        with self._thread_lock:
            if self._closed:
                raise OggError('inbox instance is closed')
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            except OSError as error:
                raise OggError('could not lock the inbox directory') from error
            try:
                yield
            finally:
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass

    def _recover_on_open(self):
        with self._locked():
            state = _load_inbox_state(self.directory)
            _sweep_temporary_files(self.directory)
            _garbage_collect_packets(self.directory, state)

    def append(self, index, page):
        """Commit exactly one raw Ogg page under the recorder's global index.

        ``index`` must be the next contiguous commit index, or the most recent
        successful index together with the exact original page bytes (an
        idempotent retry).  Any validation or ordering failure rejects the
        whole call without advancing the commit cursor.
        """
        try:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise OggError('append index must be a non-negative integer')
            if not isinstance(page, (bytes, bytearray, memoryview)):
                raise OggError('append page must be a bytes object')
            page = bytes(page)
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                _garbage_collect_packets(self.directory, state)

                # Idempotent retry of the most recent successful submission.
                if (index == state.last_index and state.last_page is not None
                        and page == state.last_page):
                    return None

                if index != state.next_index:
                    if index == state.last_index:
                        raise OggError('retry of the last append must use its original bytes')
                    raise OggError('append index is a gap or is too old')
                if state.next_index >= INBOX_PAGE_LIMIT:
                    raise OggError('inbox has reached its 4096-page limit')

                flags, granule, serial, sequence, lacing, payload = _parse_single_page(page)

                stream = state.streams.get(serial)
                if stream is None:
                    if not (flags & BOS) or sequence != 0:
                        raise OggError('a new stream must start with a BOS page numbered 0')
                    if len(state.streams) >= INBOX_STREAM_LIMIT:
                        raise OggError('an inbox holds at most two distinct stream serials')
                    stream = LogicalStream()
                    state.streams[serial] = stream
                elif flags & BOS:
                    raise OggError('BOS page for a stream serial already in the inbox')

                # Same per-page sequence/continuation/segment/packet-cap rules
                # as ogg.packets; consume mutates only the in-memory state,
                # which is discarded entirely if this call fails.
                completed = stream.consume(flags, sequence, lacing, payload)
                if not completed and granule != -1:
                    raise OggError('granule without a complete packet')

                new_items = []
                for position, packet_bytes in enumerate(completed):
                    packet_granule = (granule
                                      if position == len(completed) - 1 and granule >= 0
                                      else -1)
                    delivery = state.next_delivery + len(new_items)
                    record = _DeliveryRecord(
                        delivery=delivery, serial=serial, page=sequence,
                        granule=packet_granule, length=len(packet_bytes),
                        crc=zlib.crc32(packet_bytes) & UINT32_MAX)
                    new_items.append((record, packet_bytes))

                # Payload files are durable and named by their delivery id
                # before the state commit that publishes the delivery records.
                for record, packet_bytes in new_items:
                    _atomic_write(_packet_path(self.directory, record.delivery), packet_bytes)

                state.next_index = index + 1
                state.last_index = index
                state.last_page = page
                state.deliveries.extend(record for record, _packet in new_items)
                state.next_delivery += len(new_items)
                _atomic_write(os.path.join(self.directory, INBOX_STATE_NAME),
                              _encode_inbox_state(state))
            return None
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox append failed while persisting the page') from error

    def peek(self):
        """Return ``(delivery, Packet)`` for the earliest unacked packet.

        Returns ``None`` when no complete packet is waiting.  Repeated calls
        return the same packet until it is acknowledged.  State is read from
        disk on every call, so commits from other processes are visible.
        """
        try:
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                _garbage_collect_packets(self.directory, state)
                if not state.deliveries:
                    return None
                record = state.deliveries[0]
                try:
                    with open(_packet_path(self.directory, record.delivery), 'rb') as handle:
                        data = handle.read()
                except OSError as error:
                    raise OggError('an inbox packet payload is unreadable') from error
                if (len(data) != record.length
                        or (zlib.crc32(data) & UINT32_MAX) != record.crc):
                    raise OggError('an inbox packet failed its integrity check')
                granule = None if record.granule < 0 else record.granule
                packet = Packet(serial=record.serial, page=record.page,
                                data=data, granule=granule)
                return record.delivery, packet
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox peek failed while reading state') from error

    def ack(self, delivery):
        """Acknowledge the earliest unacked delivery.

        The most recent successful acknowledgement may be retried with its
        original delivery number; every other acknowledgement is rejected.
        """
        try:
            if isinstance(delivery, bool) or not isinstance(delivery, int) or delivery < 0:
                raise OggError('ack delivery must be a non-negative integer')
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                if delivery == state.next_ack:
                    if (not state.deliveries
                            or state.deliveries[0].delivery != delivery):
                        raise OggError('ack does not match the earliest unconfirmed packet')
                    state.deliveries.pop(0)
                    state.next_ack += 1
                    state.last_ack = delivery
                    # The state replacement is the acknowledgement commit; the
                    # payload file is reclaimed immediately afterwards.
                    _atomic_write(os.path.join(self.directory, INBOX_STATE_NAME),
                                  _encode_inbox_state(state))
                    _garbage_collect_packets(self.directory, state)
                    return None
                if delivery == state.last_ack:
                    # Lost-result retry of the last successful acknowledgement:
                    # make sure its payload is reclaimed and report success.
                    _garbage_collect_packets(self.directory, state)
                    return None
                raise OggError('ack only confirms the earliest unconfirmed delivery')
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox ack failed while persisting the acknowledgement') from error

    def close(self):
        """Release this instance's resources.  Committed work needs no close."""
        with self._thread_lock:
            if self._closed:
                return
            self._closed = True
            try:
                os.close(self._lock_fd)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def open_inbox(directory):
    """Open (or reopen) the durable Ogg page inbox rooted at ``directory``.

    The directory is prepared by the caller and is empty on first use; all
    inbox data lives beneath it and survives process exit.  One recorder and
    one transcriber may each keep their own instance open on the same machine.
    Every open, read or commit failure is reported as :class:`OggError`.
    """
    if isinstance(directory, os.PathLike):
        directory = os.fspath(directory)
    if not isinstance(directory, str) or not directory:
        raise OggError('open_inbox requires a directory path')
    directory = os.path.abspath(directory)
    try:
        os.makedirs(directory, exist_ok=True)
        os.makedirs(os.path.join(directory, INBOX_PACKETS_DIR), exist_ok=True)
        lock_fd = os.open(os.path.join(directory, INBOX_LOCK_NAME),
                          os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as error:
        raise OggError('could not open the inbox directory') from error
    inbox = Inbox(directory, lock_fd)
    try:
        inbox._recover_on_open()
    except BaseException:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        raise
    return inbox
