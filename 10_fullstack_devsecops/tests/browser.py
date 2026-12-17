"""Run with Playwright in CI. Fake API responses avoid shipping weights or private clips."""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.route("**/ready",lambda r:r.fulfill(json={"device":"cpu","threshold":.659189}))
    page.route("**/api/jobs",lambda r:r.fulfill(status=202,json={"id":"fixture"}))
    page.route("**/api/jobs/fixture",lambda r:r.fulfill(json={
        "status":"done","seconds":1.5,"result":{"status":"ok","label":0,"score":.92,"frames":20,"usable":19}}))
    page.goto("http://127.0.0.1:8080/")
    page.locator("input").set_input_files({"name":"fixture.mp4","mimeType":"video/mp4","buffer":b"synthetic"})
    page.get_by_text("Lancer l’analyse",exact=False).click()
    page.get_by_text("FAKE",exact=True).wait_for(timeout=8000)
    page.set_viewport_size({"width":375,"height":740})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    browser.close()
