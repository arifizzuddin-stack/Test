"""
01_data_collection.py - Web Crawler for Fruit Images
Role: Data Engineer
"""

import os
import time
import hashlib
import requests
from io import BytesIO
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

from icrawler.builtin import BingImageCrawler, BaiduImageCrawler
from duckduckgo_search import DDGS

FRUIT_CLASSES = ['apple', 'orange', 'banana', 'mango', 'strawberry']
IMAGES_PER_ENGINE = 500
OUTPUT_DIR = 'data/raw'

SEARCH_KEYWORDS = {
    'apple': [
        'red apple fruit', 'green apple fresh', 'apple white background',
        'fresh apples basket', 'sliced apple', 'apple fruit closeup',
        'single apple isolated', 'gala apple fruit', 'fuji apple fresh',
        'apple fruit photography'
    ],
    'orange': [
        'orange citrus fruit', 'fresh orange slices', 'orange fruit basket',
        'mandarin orange', 'navel orange fresh', 'peeled orange fruit',
        'orange fruit isolated', 'orange juice fruit', 'citrus orange fresh',
        'orange fruit photography'
    ],
    'banana': [
        'yellow banana fruit', 'fresh banana bunch', 'ripe banana',
        'banana white background', 'peeled banana fruit', 'single banana isolated',
        'banana bunch fresh', 'cavendish banana', 'banana fruit closeup',
        'banana fruit photography'
    ],
    'mango': [
        'mango tropical fruit', 'ripe mango fresh', 'sliced mango',
        'alphonso mango fruit', 'mango fruit basket', 'yellow mango fresh',
        'mango isolated white', 'cut mango fruit', 'mango fruit closeup',
        'mango fruit photography'
    ],
    'strawberry': [
        'fresh strawberry fruit', 'red strawberry basket', 'strawberry white background',
        'ripe strawberries', 'strawberry closeup', 'single strawberry isolated',
        'strawberry bunch fresh', 'strawberry fruit bowl', 'sliced strawberry',
        'strawberry fruit photography'
    ]
}

REQUEST_TIMEOUT = 10


def create_output_directories():
    print("\n" + "="*60)
    print("STEP 1: Creating output directories")
    print("="*60)
    
    for fruit in FRUIT_CLASSES:
        fruit_dir = os.path.join(OUTPUT_DIR, fruit)
        os.makedirs(fruit_dir, exist_ok=True)
        print(f"  ✓ Created: {fruit_dir}")
    
    print(f"\nAll directories created in: {OUTPUT_DIR}/")


def get_unique_filename(url, save_dir, prefix):
    url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
    existing_files = len([f for f in os.listdir(save_dir) if f.startswith(prefix)])
    return os.path.join(save_dir, f"{prefix}_{existing_files:05d}_{url_hash}.jpg")


def download_image(url, save_path):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(save_path, 'JPEG', quality=90)
            return True
    except Exception:
        pass
    return False


def count_images_in_folder(folder_path):
    if not os.path.exists(folder_path):
        return 0
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    count = 0
    for file in os.listdir(folder_path):
        if os.path.splitext(file)[1].lower() in image_extensions:
            count += 1
    return count


def crawl_google(fruit, keyword, save_dir, max_num):
    print(f"    Starting Google crawler...")
    
    try:
        chrome_options = Options()
        chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--log-level=3')
        chrome_options.add_experimental_option('excludeSwitches', ['enable-logging'])
        
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        
        search_url = f"https://www.google.com/search?q={keyword}&tbm=isch"
        driver.get(search_url)
        time.sleep(2)
        
        downloaded = 0
        scroll_count = 0
        max_scrolls = 20
        image_urls = set()
        
        while downloaded < max_num and scroll_count < max_scrolls:
            thumbnails = driver.find_elements(By.CSS_SELECTOR, "img.YQ4gaf")
            
            for img in thumbnails:
                if downloaded >= max_num:
                    break
                    
                try:
                    src = img.get_attribute('src')
                    if src and src.startswith('http') and src not in image_urls:
                        image_urls.add(src)
                        save_path = get_unique_filename(src, save_dir, f"{fruit}_google")
                        if download_image(src, save_path):
                            downloaded += 1
                except:
                    continue
            
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)
            scroll_count += 1
            
            try:
                show_more = driver.find_element(By.CSS_SELECTOR, "input.mye4qd")
                show_more.click()
                time.sleep(2)
            except:
                pass
        
        driver.quit()
        print(f"    ✓ Google: Downloaded {downloaded} images")
        return downloaded
        
    except Exception as e:
        print(f"    ⚠ Google crawler error: {e}")
        try:
            driver.quit()
        except:
            pass
        return 0


def crawl_bing(fruit, keyword, save_dir, max_num):
    print(f"    Starting Bing crawler...")
    
    try:
        crawler = BingImageCrawler(
            storage={'root_dir': save_dir},
            feeder_threads=2,
            parser_threads=2,
            downloader_threads=4
        )
        crawler.crawl(keyword=keyword, max_num=max_num, file_idx_offset='auto')
        print(f"    ✓ Bing: Crawling completed")
        return max_num
    except Exception as e:
        print(f"    ⚠ Bing crawler error: {e}")
        return 0


def crawl_baidu(fruit, keyword, save_dir, max_num):
    print(f"    Starting Baidu crawler...")
    
    try:
        crawler = BaiduImageCrawler(
            storage={'root_dir': save_dir},
            feeder_threads=2,
            parser_threads=2,
            downloader_threads=4
        )
        crawler.crawl(keyword=keyword, max_num=max_num, file_idx_offset='auto')
        print(f"    ✓ Baidu: Crawling completed")
        return max_num
    except Exception as e:
        print(f"    ⚠ Baidu crawler error: {e}")
        return 0


def crawl_duckduckgo(fruit, keyword, save_dir, max_num):
    print(f"    Starting DuckDuckGo crawler...")
    
    try:
        downloaded = 0
        
        with DDGS() as ddgs:
            results = ddgs.images(keywords=keyword, max_results=max_num * 2)
            
            for result in results:
                if downloaded >= max_num:
                    break
                    
                try:
                    image_url = result.get('image')
                    if image_url:
                        save_path = get_unique_filename(image_url, save_dir, f"{fruit}_ddg")
                        if download_image(image_url, save_path):
                            downloaded += 1
                except:
                    continue
        
        print(f"    ✓ DuckDuckGo: Downloaded {downloaded} images")
        return downloaded
        
    except Exception as e:
        print(f"    ⚠ DuckDuckGo crawler error: {e}")
        return 0


def download_fruit_images():
    print("\n" + "="*60)
    print("STEP 2: Downloading images from 4 search engines")
    print("="*60)
    print(f"Using multiple keyword variations per fruit")
    print(f"Search engines: Google, Bing, Baidu, DuckDuckGo\n")
    
    stats = {}
    images_per_keyword = IMAGES_PER_ENGINE // len(SEARCH_KEYWORDS['apple'])
    
    for fruit in FRUIT_CLASSES:
        print(f"\n{'─'*60}")
        print(f"🍎 Downloading: {fruit.upper()}")
        print(f"{'─'*60}")
        
        save_dir = os.path.join(OUTPUT_DIR, fruit)
        keywords = SEARCH_KEYWORDS[fruit]
        initial_count = count_images_in_folder(save_dir)
        
        for keyword_idx, keyword in enumerate(keywords):
            print(f"\n  Keyword {keyword_idx + 1}/{len(keywords)}: '{keyword}'")
            
            print(f"    [1/4] Google Images")
            crawl_google(fruit, keyword, save_dir, images_per_keyword)
            
            print(f"    [2/4] Bing Images")
            crawl_bing(fruit, keyword, save_dir, images_per_keyword)
            
            print(f"    [3/4] Baidu Images")
            crawl_baidu(fruit, keyword, save_dir, images_per_keyword)
            
            print(f"    [4/4] DuckDuckGo Images")
            crawl_duckduckgo(fruit, keyword, save_dir, images_per_keyword)
        
        final_count = count_images_in_folder(save_dir)
        stats[fruit] = final_count
        print(f"\n  ✓ Total for {fruit}: {final_count} images (was {initial_count})")
    
    return stats


def print_summary(stats):
    print("\n" + "="*60)
    print("DOWNLOAD SUMMARY")
    print("="*60)
    
    total = 0
    for fruit, count in stats.items():
        status = "✓" if count >= 1000 else "⚠"
        print(f"  {status} {fruit.capitalize():12s}: {count:,} images")
        total += count
    
    print(f"\n  {'─'*40}")
    print(f"  TOTAL: {total:,} images downloaded")
    print(f"  Target: {IMAGES_PER_ENGINE * 4 * len(FRUIT_CLASSES):,} images")
    
    if total < 5000:
        print("\n  ⚠ WARNING: Less than 5000 images downloaded.")
    else:
        print("\n  ✓ SUCCESS! Sufficient images collected.")
    
    print("\n  Next step: Run 02_data_preparation.py to clean and split the data.")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("FRUIT IMAGE COLLECTOR")
    print("Data Engineer Script - Part 1 of 2")
    print("="*60)
    print(f"\nFruit classes: {', '.join(FRUIT_CLASSES)}")
    print(f"Images per engine: {IMAGES_PER_ENGINE}")
    print(f"Search engines: Google, Bing, Baidu, DuckDuckGo (4 total)")
    
    create_output_directories()
    stats = download_fruit_images()
    print_summary(stats)
    
    print("\n" + "="*60)
    print("DATA COLLECTION COMPLETE!")
    print("="*60)
