"""Copy the finished results the online demo needs from output/ into demo/ and public/.

python code/export_demo.py       then commit demo/ and public/

This publishes the footage: the videos can be watched by anyone with the site's link.
"""
import shutil
from pathlib import Path

import server

ROOT = Path(__file__).resolve().parent.parent


def main():
    demo, videos = ROOT / "demo", ROOT / "public" / "videos"
    shutil.rmtree(demo, ignore_errors=True)
    shutil.rmtree(videos, ignore_errors=True)
    videos.mkdir(parents=True)
    for name, folder in server.videos().items():
        target = demo if name == "original" else demo / name
        (target / "frames").mkdir(parents=True, exist_ok=True)
        for item in ("tracking.db", "zones.json", "frames/frame_00000.jpg"):
            if (folder / item).exists():
                shutil.copy(folder / item, target / item)
        if (folder / "play.webm").exists():
            shutil.copy(folder / "play.webm", videos / f"{name}.webm")
            (target / "video_url.txt").write_text(f"/videos/{name}.webm", encoding="utf-8")
        print("exported", name)


if __name__ == "__main__":
    main()
