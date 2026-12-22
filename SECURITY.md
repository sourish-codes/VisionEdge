# Security and privacy

VisionEdge is a local research prototype, not a public service. Keep the HTTP server on loopback. The server validates request host/origin and content length, refuses cross-site calls, restricts static file paths, and limits image/clip dimensions. Uploaded originals are not saved by the server. The browser stores its visual gallery only in memory and releases media when cleared or leaving a page. Camera access is explicit, audio off. Facial cue analysis requires an affirmative consent flag; it returns grouped movement coefficients rather than landmarks or identity data.

No API keys, credentials, private media, datasets, virtual environments or pretrained checkpoints belong in Git. Use `prepare_models` to obtain checkpoints with verified TLS; never disable certificate validation or weights-only loading. Model outputs are untrusted estimates, not decisions about people.

CI is core regression checks only, not independent assurance of browser or model quality. Report bugs privately to the repository maintainer. Do not share personal or identifying images in issue reports.
