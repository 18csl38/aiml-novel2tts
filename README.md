# aiml-novel2tts (GitHub Actions Worker for `aiml.eu5.org/novel/`)

Dedicated public GitHub Actions worker (`ubuntu-latest`: 4 vCPU, 16 GB RAM, unlimited public minutes) for **`https://aiml.eu5.org/novel/`**.

- Primary storage: **Google Drive API v3** (`drive.file` scope, root folder `aiml_novel2tts`)
- Optional fallback storage: **Backblaze B2**
- Grouping: `combined` (default), `group` (every N chapters), `separate`
- Natural + chapter-number sorting + **partial publishing** progress webhooks
- Secrets live strictly in **Repo Settings → Secrets and variables → Actions**
