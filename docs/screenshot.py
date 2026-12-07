"""Screenshot the running board with the installed Chrome (dev tool; not needed to run the app).
usage: python docs/screenshot.py out.png CASE_ID [tab name]"""
import sys
from playwright.sync_api import sync_playwright

out, case = sys.argv[1], sys.argv[2]
tab = sys.argv[3] if len(sys.argv) > 3 else None
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 1750, "height": 1250})
    pg.goto(f"http://localhost:8502/?case={case}")
    pg.wait_for_selector("text=Alert queue", timeout=60000)
    pg.wait_for_timeout(3500)
    if tab:
        pg.get_by_role("tab", name=tab).click()
        pg.wait_for_timeout(2500)
    pg.screenshot(path=out, full_page=True)
    b.close()
print("saved", out)
