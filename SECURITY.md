# Security policy

Report security issues privately to **shubham.meghani.work@gmail.com**. Do not attach private datasets or credentials.

The dataset downloader accepts external tar archives. Extraction rejects path traversal, symbolic links, hard links, and device nodes. Keep those protections and add regression tests if extraction behaviour changes.

Do not commit personal images, private datasets, access tokens, or unrelated binaries.
