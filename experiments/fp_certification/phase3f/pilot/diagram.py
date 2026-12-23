"""Offline functional checks of the project figure, including every grid coordinate."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from .base import BASE,OUT,need
from .semantics import family,fp
import json


def verify():
    ref=json.loads((OUT/"combinatorics.json").read_bytes())["examples"]["9,2"]
    w=family(9,2)
    failures=[]
    for i in range(9):
        for j in range(9):
            p=fp.forward(w,(i,j,9))
            if p[9]<=max(p[:9]):failures.append(i*9+j)
    need(len(failures)==2,"template")
    with sync_playwright() as api:
        chrome=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser=api.chromium.launch(headless=True,**({"executable_path":str(chrome)} if chrome.exists() else {}))
        try:
            checks=0
            for width,theme in ((320,"light"),(740,"dark"),(1060,"light")):
                page=browser.new_page(viewport=dict(width=width,height=1000),offline=True,color_scheme=theme)
                errors=[]
                page.on("pageerror",lambda e:errors.append(str(e)))
                page.goto((BASE/"FIGURE.html").as_uri())
                for b in range(5):
                    page.locator("#steps button").nth(b).click()
                    for field,output in [("rect","right"),("rank","left")]:
                        tallies=page.locator("#"+field+" span:not(.axis)").evaluate_all("(L)=>L.map(x=>x.classList[0])")
                        need(len(tallies)==81 and tallies.count("ok")==ref[field][b] and
                             [i for i,x in enumerate(tallies) if x=="bad"]==failures,"membership")
                        need(page.locator("#"+output).text_content()==str(ref[field][b])+" / 81","counter")
                        checks+=1
                    for i,j in [(0,2),(4,1),(0,0),(8,8)]:
                        page.locator("#a").select_option(str(i))
                        page.locator("#b").select_option(str(j))
                        need(page.locator(".picked").count()==2 and
                            page.locator("#explain").text_content().startswith(f"({i}, {j}, 9)"),"selection")
                        need(not errors and page.evaluate("document.documentElement.scrollWidth<=innerWidth"),"layout")
                        checks+=1
                page.close()
            print(checks,"figure checks")
        finally:browser.close()


if __name__=="__main__":verify()
