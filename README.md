# Vision-AI

**Giving ChatGPT eyes and ears.**

Vision-AI is an independent open-source project aiming to help ChatGPT and other AI assistants understand TikTok videos through timestamped visual evidence and speech transcription.

## Development status

Experimental. The initial 1.2.3-dev engine source is now available in `engine/` and `rufus_poller/`. Standalone installation and end-to-end TikTok processing are not yet validated. See [development status](DEVELOPMENT_STATUS.md). Prototype video analysis has encountered processing timeouts; reliability is our first priority. This project is not affiliated with OpenAI or TikTok.

## Intended pipeline

Public video link → video processing → timestamped frames and speech transcript → structured evidence for AI assistants.

## Roadmap

- Improve reproducible setup instructions and complete dependency verification.
- Diagnose processing and result-delivery timeouts.
- Establish repeatable short- and long-video benchmarks.
- Improve timestamp alignment, error reporting and resource efficiency.
- Document AI assistant integration.

## Contributing

Community feedback is welcome via GitHub Issues. Proposed changes should include reproducible tests. Use only media you are authorised to process. Never include credentials or private media in reports.

## Licence

Apache License 2.0. See [LICENSE](LICENSE).
