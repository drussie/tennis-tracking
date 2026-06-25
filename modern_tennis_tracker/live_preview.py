from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from modern_tennis_tracker.export import write_json


class LivePreview:
    def __init__(self, preview_dir: Path) -> None:
        self.preview_dir = preview_dir
        self.latest_frame = preview_dir / "latest.jpg"
        self.status_file = preview_dir / "status.json"
        self.index_file = preview_dir / "index.html"

    def initialize(self, title: str) -> None:
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.write_text(_preview_html(title), encoding="utf-8")
        self.update_status(
            {
                "phase": "starting",
                "frame_number": 0,
                "frame_count": None,
                "message": "Starting analysis",
            }
        )

    def update_status(self, payload: dict[str, Any]) -> None:
        write_json(self.status_file, payload)

    def update_frame(self, frame: Any, payload: dict[str, Any]) -> None:
        cv2.imwrite(str(self.latest_frame), frame)
        self.update_status(payload)


def _preview_html(title: str) -> str:
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    body {{
      margin: 0;
      background: #101418;
      color: #f3f5f7;
      font: 15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }}
    header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 18px;
      background: #171d22;
      border-bottom: 1px solid #28313a;
    }}
    h1 {{
      margin: 0;
      font-size: 17px;
      font-weight: 650;
    }}
    #status {{
      color: #b7c0c8;
      white-space: nowrap;
    }}
    .stage {{
      display: grid;
      place-items: center;
      padding: 18px;
      overflow: hidden;
    }}
    img {{
      max-width: 100%;
      max-height: calc(100vh - 76px);
      object-fit: contain;
      background: #080a0c;
      border: 1px solid #28313a;
    }}
    .waiting {{
      color: #95a0aa;
      padding: 48px;
      border: 1px dashed #34404b;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{safe_title}</h1>
      <div id="status">Waiting for frames...</div>
    </header>
    <section class="stage">
      <img id="frame" alt="Latest annotated frame" hidden>
      <div id="waiting" class="waiting">Waiting for the first preview frame...</div>
    </section>
  </main>
  <script>
    const img = document.getElementById("frame");
    const waiting = document.getElementById("waiting");
    const statusEl = document.getElementById("status");

    async function tick() {{
      const stamp = Date.now();
      try {{
        const response = await fetch(`status.json?ts=${{stamp}}`, {{ cache: "no-store" }});
        if (response.ok) {{
          const status = await response.json();
          const total = status.frame_count ? `/${{status.frame_count}}` : "";
          statusEl.textContent = `${{status.phase}} frame ${{status.frame_number ?? 0}}${{total}} - ${{status.message ?? ""}}`;
        }}
      }} catch (error) {{
        statusEl.textContent = "Waiting for status...";
      }}

      img.onload = () => {{
        waiting.hidden = true;
        img.hidden = false;
      }};
      img.src = `latest.jpg?ts=${{stamp}}`;
    }}

    setInterval(tick, 350);
    tick();
  </script>
</body>
</html>
"""
