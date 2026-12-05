# Vision-AI - Experimental Development

## Mission
Giving ChatGPT eyes and ears.

## Initial development baseline
- Source version: 1.2.3-dev
- Python syntax checks: 25/25 passed
- Gitleaks: No secrets detected
- Worker and pipeline tests: 9/14 passed
- Whisper CLI startup: Passed

## Known issues
- TikTok processing requests can time out.
- Speech transcription integration requires debugging.
- Five worker/pipeline tests currently return errors.
- Standalone installation requires further validation.
- Four additional engine tests remain unverified.

## Community priorities
1. Improve processing reliability.
2. Resolve speech transcription errors.
3. Improve long-video handling.
4. Establish reproducible automated tests.
5. Improve AI assistant integration.

## Third-party attribution
Scene Search adapted code retains its original MIT
licence in rufus_poller/vision_timeline/.

This is experimental software, not production-ready.
