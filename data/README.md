# data/

This directory is **git-ignored**. It holds runtime data that must never be committed.

## Expected structure

```
data/
├── videos/          # Public sample videos for development (download manually)
│   └── README.md    # Links to sources (UCF-Crime, CCTV datasets, etc.)
├── annotations/     # Zone polygon files and event ground-truth labels
└── recordings/      # Real home footage — NEVER upload anywhere
```

## Downloading sample videos

Until real camera footage is available, use public datasets:
- **UCF-Crime**: https://www.crcv.ucf.edu/projects/real-world/
- **ShanghaiTech Campus**: search for the anomaly detection subset
- **VIRAT**: https://viratdata.org/

Place downloaded videos under `data/videos/`. They are excluded from git via `.gitignore`.
