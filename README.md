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
