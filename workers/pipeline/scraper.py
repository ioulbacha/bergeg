import os
import time
import cv2
import requests
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


class ImageScraper:
    def __init__(self, url: str):
        self.url = url
        
        # Configure Headless Chrome Options
        chrome_options = Options()
        chrome_options.add_argument("--headless=new")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        
        # Dynamically locate the Chromium binary on Debian/Ubuntu
        chromium_path = "/usr/bin/chromium" if os.path.exists("/usr/bin/chromium") else "/usr/bin/chromium-browser"
        chrome_options.binary_location = chromium_path
        
        # Driver path installed via apt-get chromium-driver
        driver_path = "/usr/bin/chromedriver" if os.path.exists("/usr/bin/chromedriver") else "/usr/lib/chromium-browser/chromedriver"
        
        print(f"[INFO] Opening Chromium using binary: {chromium_path} and driver: {driver_path}")
        service = Service(executable_path=driver_path)
        
        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        self.driver.set_page_load_timeout(15)
        
        try:
            self.driver.get(self.url)
        except Exception as e:
            print(f"[WARN] Initial page load timeout or error for {self.url}: {e}")

    def fetch_frame(self):
        try:
            print("[INFO] Refreshing camera feed...")
            refresh_button = self.driver.find_element(By.ID, "layoutpanel")
            refresh_button.click()
            
            # Allow time for camera feed DOM to update
            time.sleep(2)

            img_element = self.driver.find_element(By.ID, "Image1")
            img_url = img_element.get_attribute("src")

            if not img_url:
                print("[WARN] Found image element, but 'src' attribute was empty.")
                return None

            # Pass browser session cookies to bypass potential scraper blocks
            session = requests.Session()
            for cookie in self.driver.get_cookies():
                session.cookies.set(cookie['name'], cookie['value'])

            response = session.get(img_url, timeout=10)

            if response.status_code == 200:
                img_array = np.frombuffer(response.content, np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                return frame
            else:
                print(f"[WARN] HTTP {response.status_code} when fetching image from {img_url}")
                return None

        except Exception as err:
            print(f"[ERROR] Failed to scrape frame from {self.url}: {err}")
            return None

    def close(self):
        """Safely close Chrome browser session."""
        if hasattr(self, 'driver') and self.driver is not None:
            try:
                self.driver.quit()
                print("[INFO] ChromeDriver successfully closed.")
            except Exception as e:
                print(f"[WARN] Exception while closing driver: {e}")

    def __del__(self):
        self.close()