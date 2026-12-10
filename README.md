# Ogg packet ingest

`ogg.packets(binary_stream)` reconstructs opaque packets from Ogg version 0 pages. It checks the page CRC before consuming its segments, separates interleaved stream serials, enforces continuation and sequence numbers, and assigns each page's granule position to its last completed packet. A bad page raises `OggError`; all previously yielded packets remain delivered. The strict profile requires a start and end for every serial, accepts up to 32 serials, and caps each packet at 1 MiB. Codec payloads are opaque.

Python 3.11 standard library with a blocking binary stream. The original synthetic fixture interleaves a second serial while constructing a 260-byte packet across pages.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo delivers lengths 3, 260, 0 and 2, then alters the final page and rejects its CRC while retaining the previously completed auxiliary packet.
