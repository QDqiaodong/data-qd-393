# Ogg packet ingest

`ogg.packets(binary_stream)` reconstructs opaque packets from Ogg version 0 pages. It checks the page CRC before consuming its segments, separates interleaved stream serials, enforces continuation and sequence numbers, and assigns each page's granule position to its last completed packet. A bad page raises `OggError`; all previously yielded packets remain delivered. The strict profile requires a start and end for every serial, accepts up to 32 serials, and caps each packet at 1 MiB. Codec payloads are opaque.

## Exchange volumes

`ogg.build_exchange(records, *, page_bytes, page_limit)` produces a single delivery containing two byte strings:

- `blob` is a sequentially readable Ogg volume. Feeding it to `ogg.packets` yields the submitted packets in their input completion order, with the same serials, bytes and granule time stamps.
- `catalog` is a self-contained random-access index (at most 16 KiB) that locates every packet and records its length and CRC-32. A packet whose record carries a `read_budget` gets a ticket: up to two byte ranges whose combined request size stays within that budget.

Each record is `(serial, data, granule, read_budget)`. A volume holds 1–16 packets over at most 4 streams, with at most 1 MiB of payload and at most four tickets. `page_bytes` (300–65,307) bounds the size of every rendered page and `page_limit` (1–64) bounds the page count. Granule-bearing packets are placed as the last completion on their page so the time stamp survives sequential reading. If no layout satisfies the page quotas, or a ticket cannot be honored within its budget, `OggError` is raised and nothing partial is returned.

`ogg.fetch_exchange(catalog, read_at, serial, ordinal)` returns one ticketed packet's bytes. `read_at(offset, size)` performs a bounded range read against the stored volume and may short-read or raise `OSError`; either failure, a missing ticket, or a CRC/length mismatch raises `OggError`. At most two ranges are requested and their total size never exceeds the ticket budget. Truncation outside the requested packet does not affect it, and a failed call can be retried against the correct volume with the same catalog. The sequential `ogg.packets` entry point still rejects any truncated page.

Python 3.11 standard library with a blocking binary stream. The original synthetic fixture interleaves a second serial while constructing a 260-byte packet across pages.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo delivers lengths 3, 260, 0 and 2, then alters the final page and rejects its CRC while retaining the previously completed auxiliary packet.

## Opus listening clips

`ogg.clip_opus(read_at, length, windows, destination)` cuts 1–8 sample-accurate, independently playable `1.ogg … N.ogg` segments from one Ogg Opus recording delivered through the random-access `read_at(offset, size)` archive interface (short reads and `OSError` are translated to `OggError`). `length` is the recording byte count.

The supported profile is a single logical stream with OpusHead version 1, channel mapping family 0 and one or two channels, timeline counted from decoded sample 0, at most 32 MiB / 4096 pages, OpusTags up to 64 KiB and audio packets up to 4096 bytes. The whole volume is validated before anything is published: every Ogg page CRC, the OpusHead/OpusTags packets, Opus packet TOC durations (codes 0–3, including multi-frame packets) and every granule position against the packet durations. A missing EOS page, a non-final granule that disagrees with the completed packet durations, or an EOS end trim larger than the last audio packet is rejected. The audible range is `[pre-skip, EOS granule)` in decoded 48 kHz coordinates.

Each `windows` entry is an integer `[start, end)` interval in that audible timeline (0 is the first audible sample); overlaps are allowed and outputs follow input order. A clip keeps one contiguous run of the source's complete, byte-identical audio packets: it starts at the packet covering `start − 3840` decoded samples when enough history exists (otherwise at the first audio packet, giving at least 3840 samples of decoder pre-roll where available) and ends with the packet containing the interval's last sample. The output keeps the original OpusTags and the original OpusHead bytes except for a recomputed `pre-skip`; its own `pre-skip` and EOS granule are chosen so a standard player plays exactly the requested interval, with every sample outside it discarded.

Validation is streaming and metadata-compact (packet locations plus CRC-32, no retained audio payloads). One validation pass reads every source byte once; delivery reads each union packet at most once and confirms the read-back CRC against the pass-1 value, so a switched archive copy at the same offsets is detected. Total bytes requested through `read_at` stay within twice `length`, and new Python allocation peak stays well under 3 MiB. Clips are rendered into a private staging directory next to `destination`, each re-parsed against the Opus timing contract, and the directory is renamed into place only after the whole batch passes; any failure removes the staging area and raises `OggError`, leaving no `destination` (an existing destination is never overwritten, and the same path can be retried with a correct source).

`test_clip_opus.py` plus the spec-accurate synthetic builder `opus_fixture.py` cover the acceptance scenario (non-zero pre-skip, code-3 multi-frame packets, legal EOS tail trim, two overlapping non-packet-aligned windows, byte-identical packets/pre-roll/endpoints), the CRC-preserving illegal-EOS mutation and restore-retry, the >3 MiB overlapping cut with read-budget and `tracemalloc` peak checks, limit boundaries, reader failures/copy-switch detection and destination rules.

