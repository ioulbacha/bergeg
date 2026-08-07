print("[INFO] Importing libaries")
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import requests
import os
import time
from datetime import datetime, timedelta
import random

# URL of the webcam
url = "https://cams.its-viennaregion.at/itswebcamviewer/SingleScreen.aspx?camname=itscam49&noITS=true"

# Folder path to store imges 
folder_path = r"C:\Users\ohamid\Desktop\Urban-Parking-Behavior\Raw Test IMG\Ground_Truth"

total_duration = 60*60*13 # seconds total runtime (seconds)
interval = 60        # time between scraping (seconds)
number_of_buffer_photo = 2 # buffer photos 
snapshot_rate = 5   # time between buffer photos rate (seconds)

# initial variables 
start_time = time.time()
end_time = start_time + total_duration

# Setup Chrome
print("[INFO] Installing ChromeDriver")
service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service)

# Open the webcam page
print("[INFO] Opening Webcam")
driver.get(url)
time.sleep(5)  # wait for page to load

while time.time() < end_time:
    print("[INFO] Refreshing camera feed...")
    refresh_button = driver.find_element("id", "layoutpanel")
    refresh_button.click()
    time.sleep(2)

    for i in range(number_of_buffer_photo):
        print(f"[INFO] Capturing image {i+1}/{number_of_buffer_photo}...")
        img_element = driver.find_element("id", "Image1")
        img_url = img_element.get_attribute("src")
        
        response = requests.get(img_url)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(folder_path, f"itscam66_{timestamp}.jpg")
        
        with open(file_path, "wb") as f:
            f.write(response.content)
        
        if i < number_of_buffer_photo - 1:
            print(f"[WAIT] Sleeping {snapshot_rate:.2f}s before next buffer capture...")
            sleep_time = snapshot_rate + random.uniform(0, 1)
            time.sleep(sleep_time)
    
    # Wait for the next iteration
    if time.time() < end_time:
        print(f"[NEXT] Waiting {interval}s for the next cycle...")
        time.sleep(interval)