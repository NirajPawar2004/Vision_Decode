"""End-to-end Playwright browser verification and genuine UI screenshot capture."""

from __future__ import annotations

import http.server
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOTS_DIR = REPO_ROOT / "research" / "screenshots"
BACKEND_PY = REPO_ROOT / "backend" / ".venv" / "Scripts" / "python.exe"


def _gen_page_png(style: str, seed: int, width: int = 640, height: int = 480) -> bytes:
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 248, dtype=np.uint8)
    slant, thick, y_step, x_step, amp = (
        (0.0, 4, 56, 28, 14)
        if style == "A"
        else (18.0, 2, 42, 18, 9)
        if style == "B"
        else (-22.0, 3, 48, 22, 18)
    )
    for y_base in range(60, height - 45, y_step):
        x = 36 + int(rng.integers(0, 12))
        while x < width - 50:
            pts = []
            seg_len = int(rng.integers(4, 8))
            for s in range(seg_len):
                px = x + s * 6 + int(slant * 0.35 * (s % 2))
                py = (
                    y_base + int(amp * np.sin(s * 1.1 + seed))
                    if style == "A"
                    else y_base + int(amp * np.cos(s * 1.9 + seed)) + (s % 2) * 5
                    if style == "B"
                    else y_base + (amp if s % 2 == 0 else -amp)
                )
                pts.append([px, py])
            pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_arr], isClosed=False, color=(20, 24, 32), thickness=thick, lineType=cv2.LINE_AA)
            x += seg_len * 6 + x_step + int(rng.integers(0, 10))
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def create_fixture_pngs(tmp_dir: Path) -> dict[str, Path]:
    import cv2
    import numpy as np

    paths: dict[str, Path] = {}
    for style, prefix in [("A", "alpha"), ("B", "beta")]:
        for i in range(4):
            p = tmp_dir / f"{prefix}_{i}.png"
            p.write_bytes(_gen_page_png(style, seed=100 * (1 if style == "A" else 2) + i))
            paths[f"{prefix}_{i}"] = p

    unk = tmp_dir / "unknown_gamma.png"
    unk.write_bytes(_gen_page_png("C", seed=777))
    paths["unknown"] = unk

    printed = np.full((320, 640, 3), 250, dtype=np.uint8)
    cv2.putText(printed, "Decode Vision OCR 2026", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 20, 30), 3)
    cv2.putText(printed, "Local Computer Vision Lab", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 30, 40), 2)
    printed_p = tmp_dir / "printed_sample.png"
    cv2.imwrite(str(printed_p), printed)
    paths["printed"] = printed_p
    return paths


def start_spa_dist_server(dist_dir: Path, port: int = 4173):
    class SpaHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dist_dir), **kwargs)

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            req_path = self.path.split("?")[0].lstrip("/")
            candidate = dist_dir / req_path
            if req_path and (not candidate.exists() or candidate.is_dir()):
                self.path = "/index.html"
            return super().do_GET()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), SpaHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def main() -> None:
    import os

    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="decode_vision_e2e_"))
    data_dir = tmp_dir / "app_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["DECODE_VISION_DATA_DIR"] = str(data_dir)
    env["DECODE_VISION_ENV"] = "e2e_test"

    backend_log = open(tmp_dir / "backend.log", "w", encoding="utf-8")
    backend_proc = subprocess.Popen(
        [str(BACKEND_PY), "run_server.py", "--host", "127.0.0.1", "--port", "8765"],
        cwd=str(REPO_ROOT / "backend"),
        env=env,
        stdout=backend_log,
        stderr=subprocess.STDOUT,
    )
    spa_server = start_spa_dist_server(REPO_ROOT / "frontend" / "dist", port=4173)

    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        deadline = time.time() + 40.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8765/api/v1/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.4)
        else:
            raise RuntimeError("Backend did not become ready in 40s")

        fixtures = create_fixture_pngs(tmp_dir)

        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="msedge", headless=True)
            except Exception:
                browser = p.chromium.launch(headless=True)

            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            try:
                # 1. Open app & perform real pairing flow
                page.goto("http://127.0.0.1:4173/", wait_until="domcontentloaded")
                page.get_by_role("button", name="Pair Session").click()
                page.get_by_role("button", name="Generate Pairing Request").click()
                page.wait_for_selector("text=Open Local Approval Window")

                pair_page = context.new_page()
                pair_page.goto("http://127.0.0.1:8765/pair", wait_until="domcontentloaded")
                pair_text = pair_page.inner_text("body")
                m = re.search(r"\b(\d{6})\b", pair_text)
                assert m, f"Could not find 6-digit pairing code: {pair_text}"
                code = m.group(1)
                pair_page.close()

                page.get_by_placeholder("e.g. 482915").fill(code)
                page.get_by_role("button", name="Authorize Browser Session").click()
                page.wait_for_selector("text=Engine Connected", timeout=15000)
                time.sleep(0.5)
                page.screenshot(path=str(SCREENSHOTS_DIR / "01_overview_dashboard.png"))

                # 2. Register two test-fixture writers & upload 4 pages each
                for label, prefix in [("Test Fixture Writer Alpha", "alpha"), ("Test Fixture Writer Beta", "beta")]:
                    page.goto("http://127.0.0.1:4173/dna/register", wait_until="domcontentloaded")
                    page.get_by_placeholder("Enter participant full name").fill(label)
                    page.locator("input[type='checkbox']").check()
                    page.get_by_role("button", name="Register Writer").click()
                    page.wait_for_selector("text=WR-", timeout=10000)

                    files_to_upload = [str(fixtures[f"{prefix}_{i}"]) for i in range(4)]
                    page.locator("input[type='file'][multiple]").set_input_files(files_to_upload)
                    page.wait_for_selector("text=Processed 4 Page(s)", timeout=45000)
                    if prefix == "alpha":
                        time.sleep(0.3)
                        page.screenshot(path=str(SCREENSHOTS_DIR / "02_register_writer.png"))

                # 3. Writer Profiles page
                page.goto("http://127.0.0.1:4173/dna/profiles", wait_until="domcontentloaded")
                page.wait_for_selector("text=Test Fixture Writer Alpha")
                page.screenshot(path=str(SCREENSHOTS_DIR / "03_writer_profiles.png"))

                # 4. Update min_pages=4 in Settings so 4-page fixture writers are eligible, and run Benchmark
                page.goto("http://127.0.0.1:4173/settings", wait_until="domcontentloaded")
                page.wait_for_selector("text=Integrity: OK", timeout=15000)
                time.sleep(0.4)
                min_input = page.locator("input[type='number']").first
                min_input.fill("4")
                page.get_by_role("button", name="Save Configuration").click()
                page.wait_for_selector("text=Settings Saved", timeout=10000)

                page.get_by_role("button", name="Run CPU vs GPU Benchmark").click()
                page.wait_for_selector("text=samples/s", timeout=30000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "10_settings_benchmark.png"))

                # Navigate to Train Model and execute real training
                page.goto("http://127.0.0.1:4173/dna/train", wait_until="domcontentloaded")
                page.wait_for_selector("text=Test Fixture Writer Alpha", timeout=15000)
                page.wait_for_selector("text=Eligible", timeout=15000)
                epochs_input = page.locator("input[type='number']").first
                epochs_input.fill("4")
                page.get_by_role("button", name="Start Training").click()
                page.wait_for_selector("text=Training completed!", timeout=90000)
                time.sleep(0.6)
                page.screenshot(path=str(SCREENSHOTS_DIR / "04_train_model.png"), full_page=True)

                # Check Writing DNA on unseen & registered pages
                page.goto("http://127.0.0.1:4173/dna/check", wait_until="domcontentloaded")
                page.locator("input[type='file']").set_input_files(str(fixtures["alpha_0"]))
                page.get_by_role("button", name="Start Handwriting Analysis").click()
                page.wait_for_selector("text=Top Registered Candidates", timeout=30000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "04b_check_dna.png"), full_page=True)

                # 5. Digit Recognition Canvas drawing test
                page.goto("http://127.0.0.1:4173/recognition/digit", wait_until="domcontentloaded")
                canvas = page.locator("canvas").first
                box = canvas.bounding_box()
                assert box is not None
                page.mouse.move(box["x"] + box["width"] * 0.35, box["y"] + box["height"] * 0.25)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.65, box["y"] + box["height"] * 0.25, steps=8)
                page.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.75, steps=10)
                page.mouse.up()
                page.get_by_role("button", name="Recognize", exact=True).click()
                page.wait_for_selector("text=Class Probability Distribution", timeout=20000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "05_digit_recognition.png"))

                # 6. Character Recognition Canvas drawing test
                page.goto("http://127.0.0.1:4173/recognition/character", wait_until="domcontentloaded")
                canvas = page.locator("canvas").first
                box = canvas.bounding_box()
                assert box is not None
                page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.2)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.35, box["y"] + box["height"] * 0.8, steps=8)
                page.mouse.up()
                page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.2)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.65, box["y"] + box["height"] * 0.8, steps=8)
                page.mouse.up()
                page.mouse.move(box["x"] + box["width"] * 0.40, box["y"] + box["height"] * 0.55)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.60, box["y"] + box["height"] * 0.55, steps=6)
                page.mouse.up()
                page.get_by_role("button", name="Recognize", exact=True).click()
                page.wait_for_selector("text=Top-5 Predictions", timeout=20000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "06_character_recognition.png"))

                # 7. Word & Text Recognition
                page.goto("http://127.0.0.1:4173/recognition/text", wait_until="domcontentloaded")
                page.locator("input[type='file']").set_input_files(str(fixtures["printed"]))
                page.wait_for_selector("text=Editable Recognized Output", timeout=45000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "07_text_recognition.png"))

                # 8. Toolkit Labs (Feature Extraction)
                page.goto("http://127.0.0.1:4173/toolkit?lab=features", wait_until="domcontentloaded")
                page.locator("input[type='file']").set_input_files(str(fixtures["alpha_0"]))
                page.get_by_role("button", name="Execute Lab").click()
                page.wait_for_selector("text=HOG Visualization", timeout=25000)
                page.screenshot(path=str(SCREENSHOTS_DIR / "08_toolkit_features.png"))

                # 9. Developers & About + Light mode + Mobile check
                page.goto("http://127.0.0.1:4173/about", wait_until="domcontentloaded")
                page.wait_for_selector("text=Niraj Pawar")
                page.screenshot(path=str(SCREENSHOTS_DIR / "09_about_developers.png"))

                page.get_by_role("button", name="Toggle theme").click()
                time.sleep(0.3)
                page.screenshot(path=str(SCREENSHOTS_DIR / "09b_about_light_theme.png"))
                page.get_by_role("button", name="Toggle theme").click()

                page.set_viewport_size({"width": 390, "height": 844})
                page.goto("http://127.0.0.1:4173/", wait_until="domcontentloaded")
                time.sleep(0.3)
                page.screenshot(path=str(SCREENSHOTS_DIR / "11_mobile_responsive.png"))
            except Exception as exc:
                page.screenshot(path=str(SCREENSHOTS_DIR / "_debug_failure.png"))
                print("DEBUG URL:", page.url)
                print("DEBUG BODY:", page.inner_text("body")[:1200])
                print("DEBUG CONSOLE:", console_errors)
                raise exc
            finally:
                browser.close()

        print(f"Playwright verification complete! Screenshots saved to {SCREENSHOTS_DIR}")
        print(f"Console errors: {len(console_errors)} | Page errors: {len(page_errors)}")
        if console_errors:
            print("Console error samples:", console_errors[:5])
        if page_errors:
            print("Page errors:", page_errors)
            sys.exit(1)
    finally:
        backend_proc.terminate()
        spa_server.shutdown()
        backend_proc.wait(timeout=10)
        backend_log.close()


if __name__ == "__main__":
    main()
