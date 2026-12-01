import hashlib
import os
import subprocess
import time
from urllib.parse import urlparse
import cv2
import numpy as np
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
import sys

class ImageScraper:
    # Add SHA-256 hex digests of known "rendering / loading / offline" images here
    BLOCKED_FRAME_HASHES = set()

    # Conservative defaults for low-res/webcam streams; tune against sample good vs. bad frames
    MIN_STD_DEV = 12.0
    MIN_SHARPNESS = 15.0
    BLOCK_DUPLICATE_CONSECUTIVE_FRAMES = True

    # Class-level cache for resolved stream URLs: {source_url: (stream_url, resolved_at)}
    _STREAM_CACHE: dict[str, tuple[str, float]] = {}
    STREAM_CACHE_TTL_SECONDS = 180.0
    STREAM_FORMAT_SELECTOR = "270/232/bv*"

    def __init__(self, url: str):
        self.url = url
        self._last_accepted_hash = None
        self.driver = None

        if self._is_stream_embed_url(self.url):
            print(f"[INFO] Detected embed/YouTube stream URL; skipping Selenium for {self.url}", flush=True)
            return

        # Configure Headless Chrome Options
        chrome_options = Options()
        chrome_options.add_argument("--headless=new")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")

        # Dynamically locate the Chromium binary on Debian/Ubuntu
        chromium_path = (
            "/usr/bin/chromium"
            if os.path.exists("/usr/bin/chromium")
            else "/usr/bin/chromium-browser"
        )
        chrome_options.binary_location = chromium_path

        # Driver path installed via apt-get chromium-driver
        driver_path = (
            "/usr/bin/chromedriver"
            if os.path.exists("/usr/bin/chromedriver")
            else "/usr/lib/chromium-browser/chromedriver"
        )

        print(f"[INFO] Opening Chromium using binary: {chromium_path} and driver: {driver_path}", flush=True)
        service = Service(executable_path=driver_path)

        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        self.driver.set_page_load_timeout(15)

        try:
            self.driver.get(self.url)
        except Exception as e:
            print(f"[WARN] Initial page load timeout or error for {self.url}: {e}", flush=True)

    @staticmethod
    def _is_stream_embed_url(url: str) -> bool:
        host = (urlparse(url or "").netloc or "").lower()
        return any(
            domain in host
            for domain in ("camstreamer.com", "youtube.com", "youtu.be")
        )

    def _resolve_stream_url(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        cached = self._STREAM_CACHE.get(self.url)
        if not force_refresh and cached is not None:
            stream_url, resolved_at = cached
            if (now - resolved_at) < self.STREAM_CACHE_TTL_SECONDS:
                return stream_url

        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "-f",
            self.STREAM_FORMAT_SELECTOR,
            "-g",
            self.url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(f"yt-dlp returned no playable stream URL for {self.url}")

        stream_url = lines[0]
        self._STREAM_CACHE[self.url] = (stream_url, now)
        return stream_url

    @staticmethod
    def _grab_stream_frame_bytes(stream_url: str, timeout: int = 20) -> bytes | None:
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            stream_url,
            "-frames:v",
            "1",
            "-update",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if proc.returncode != 0 or not proc.stdout:
            return None
        return proc.stdout

    def _fetch_stream_frame(self):
        """Fetch and validate a single frame from CamStreamer / YouTube via yt-dlp + ffmpeg."""
        for attempt in range(1, 4):
            try:
                print(f"[Scraper] stream fetch attempt {attempt}/3", flush=True)
                force_refresh = attempt > 1
                stream_url = self._resolve_stream_url(force_refresh=force_refresh)
                raw_bytes = self._grab_stream_frame_bytes(stream_url)

                if not raw_bytes and not force_refresh:
                    print("[Scraper] cached stream URL failed; forcing fresh yt-dlp resolution", flush=True)
                    stream_url = self._resolve_stream_url(force_refresh=True)
                    raw_bytes = self._grab_stream_frame_bytes(stream_url)

                if not raw_bytes:
                    print("[Scraper] rejected: ffmpeg returned empty frame bytes", flush=True)
                    continue

                frame = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.size == 0:
                    print("[Scraper] rejected: stream frame could not be decoded as an image", flush=True)
                    continue

                height, width = frame.shape[:2]
                if width < 64 or height < 64:
                    print(f"[Scraper] rejected: image is too small ({width}x{height})", flush=True)
                    continue

                is_bad, detail = self._is_rendering_or_placeholder(frame, raw_bytes, stream_url)
                if is_bad:
                    print(f"[Scraper] rejected rendering/placeholder frame: {detail}", flush=True)
                    time.sleep(1)
                    continue

                self._last_accepted_hash = detail
                print(
                    f"[Scraper] accepted stream image: {width}x{height}, {len(raw_bytes)} bytes",
                    flush=True,
                )
                return frame
            except Exception as err:
                print(f"[Scraper] stream attempt {attempt}/3 failed: {err}", flush=True)

        print("[Scraper] no valid stream frame was captured; no frame will be stored", flush=True)
        return None

    def _wait_for_image_ready(self, timeout: int = 8):
        """Wait until #Image1 exists and has finished loading with valid natural dimensions."""
        WebDriverWait(self.driver, timeout).until(
            lambda d: d.execute_script(
                """
                const img = document.getElementById('Image1');
                return Boolean(
                    img &&
                    img.complete &&
                    img.naturalWidth >= 64 &&
                    img.naturalHeight >= 64
                );
                """
            )
        )

    def _is_rendering_or_placeholder(
        self, frame: np.ndarray, raw_bytes: bytes, img_url: str
    ) -> tuple[bool, str]:
        """Detect loading/rendering/placeholder/unupdated frames before accepting them."""
        url_lower = (img_url or "").lower()
        for bad_token in (
            "loading",
            "bildwirdgeladen",
            "placeholder",
            "offline",
            "spinner",
            "no_signal",
            "unavailable",
        ):
            if bad_token in url_lower:
                return True, f"URL matches placeholder token '{bad_token}'"

        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in self.BLOCKED_FRAME_HASHES:
            return True, f"frame matches blocked hash {digest[:12]}"

        if self.BLOCK_DUPLICATE_CONSECUTIVE_FRAMES and digest == self._last_accepted_hash:
            return True, f"frame identical to previous accepted frame ({digest[:12]})"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        std_dev = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if std_dev < self.MIN_STD_DEV:
            return True, f"frame contrast/variation too low (std={std_dev:.1f} < {self.MIN_STD_DEV})"

        if sharpness < self.MIN_SHARPNESS:
            return True, f"frame too flat/blurry/unrendered (sharpness={sharpness:.1f} < {self.MIN_SHARPNESS})"

        return False, digest

    def fetch_frame(self):
        """Fetch only verified, non-rendering camera image bytes via #Image1 or stream resolver."""
        if self._is_stream_embed_url(self.url):
            return self._fetch_stream_frame()

        last_img_url = None
        for attempt in range(1, 4):
            try:
                print(f"[Scraper] camera fetch attempt {attempt}/3", flush=True)
                refresh_button = self.driver.find_element(By.ID, "layoutpanel")
                refresh_button.click()

                try:
                    self._wait_for_image_ready(timeout=8)
                except Exception:
                    print("[Scraper] warning: timed out waiting for #Image1 load state; inspecting anyway", flush=True)

                time.sleep(1)

                img_element = self.driver.find_element(By.ID, "Image1")
                img_url = img_element.get_attribute("currentSrc") or img_element.get_attribute("src")
                print(f"[Scraper] resolved #Image1 URL: {img_url}", flush=True)

                if not img_url:
                    print("[Scraper] rejected: image source is empty", flush=True)
                    continue

                if attempt > 1 and img_url == last_img_url:
                    print("[Scraper] warning: #Image1 URL did not change after refresh click", flush=True)
                last_img_url = img_url

                session = requests.Session()
                for cookie in self.driver.get_cookies():
                    session.cookies.set(cookie["name"], cookie["value"])
                session.headers.update({
                    "Referer": self.url,
                    "User-Agent": self.driver.execute_script("return navigator.userAgent"),
                    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                })

                response = session.get(img_url, timeout=10)
                content_type = response.headers.get("Content-Type", "").lower()
                if response.status_code != 200:
                    print(f"[Scraper] rejected: HTTP {response.status_code} for {img_url}", flush=True)
                    continue
                if not content_type.startswith("image/"):
                    print(f"[Scraper] rejected: non-image content type '{content_type}'", flush=True)
                    continue

                frame = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.size == 0:
                    print("[Scraper] rejected: response could not be decoded as an image", flush=True)
                    continue

                height, width = frame.shape[:2]
                if width < 64 or height < 64:
                    print(f"[Scraper] rejected: image is too small ({width}x{height})", flush=True)
                    continue

                is_bad, detail = self._is_rendering_or_placeholder(frame, response.content, img_url)
                if is_bad:
                    print(f"[Scraper] rejected rendering/placeholder frame: {detail}", flush=True)
                    time.sleep(1)
                    continue

                self._last_accepted_hash = detail
                print(
                    f"[Scraper] accepted actual image: {width}x{height}, "
                    f"{len(response.content)} bytes from {img_url}",
                    flush=True,
                )
                return frame
            except Exception as err:
                print(f"[Scraper] attempt {attempt}/3 failed: {err}", flush=True)

        print("[Scraper] no valid source image was captured; no frame will be stored", flush=True)
        return None

    def close(self):
        """Safely close Chrome browser session."""
        if hasattr(self, "driver") and self.driver is not None:
            try:
                self.driver.quit()
                print("[INFO] ChromeDriver successfully closed.", flush=True)
            except Exception as e:
                print(f"[WARN] Exception while closing driver: {e}", flush=True)
            finally:
                self.driver = None

    def __del__(self):
        self.close()