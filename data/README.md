# Local Data Directory

Do **not** commit original videos, extracted frames, or large datasets to Git.

Recommended local layout (all contents except this file are gitignored):

```text
data/
├── videos/    # Source video files (.mp4, etc.)
└── queries/   # Optional local query / annotation files (commit only if permitted & non-sensitive)
```
