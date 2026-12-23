"""Offline interaction and layout regression of the project's HTML report."""
from playwright.sync_api import sync_playwright
from .atlas import assemble,ROOT
from ..pipeline import require
import argparse
from pathlib import Path
import json
import tempfile


def validate(preview):
    data=assemble(preview)
    if not preview:require(data==(ROOT/"atlas.html").read_bytes(),"different rendered file")
    with sync_playwright() as api:
        exe=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser=api.chromium.launch(headless=True,**({"executable_path":str(exe)} if exe.exists() else {}))
        try:
            total=0
            for width,scheme in [(320,"light"),(720,"dark"),(1130,"light")]:
                page=browser.new_page(viewport=dict(width=width,height=1024),color_scheme=scheme,offline=True)
                errors=[]
                page.on("pageerror",lambda err:errors.append(str(err)))
                page.set_content(data.decode("utf8"))
                def layout():
                    require(page.locator("body").evaluate("(b)=>b.scrollWidth<=window.innerWidth"),"document width")
                    require(not errors,str(errors))
                require(page.locator("#net").text_content().startswith("9 "),"3 by 5")
                for label in ("3 × 5","7 × 10","8 × 8","8 × 2"):
                    page.locator("#gridChoice").select_option(label=label)
                    for value in ("2","3","4","16"):
                        page.locator("#feedback").select_option(value)
                        page.locator("#moves").press("End")
                        require(page.locator("#grid .uncertain").count()==1,"saturation")
                        page.locator("#moves").press("Home")
                        require(page.locator("#net").text_content().startswith("0 "),"origin")
                        layout()
                        total+=2
                page.get_by_role("button",name="实际覆盖").click()
                for phase in ("confirm","public"):
                    page.locator("#phase").select_option(phase)
                    for fee in ("0","1","2","full"):
                        page.locator("#fee").select_option(fee)
                        require(page.locator("#cutTable tr").count()>=1 and
                                "NaN" not in page.locator("#coverage").inner_text(),"coverage data")
                        layout()
                        total+=1
                page.get_by_role("button",name="同集成本").click()
                for i in range(page.locator("#costCohort option").count()):
                    page.locator("#costCohort").select_option(index=i)
                    for name in ("warm","cold"):
                        page.locator("#cold").select_option(name)
                        require(len(page.locator("#timeTop").inner_text())>5 and
                                "NaN" not in page.locator("#cost").inner_text(),"cost data")
                        layout()
                        total+=1
                page.get_by_role("button",name="三个边界例").click()
                for idx in (0,1,2):
                    page.locator("#caseID").select_option(index=idx)
                    require(("严格胜出" in page.locator("#cellresult").text_content())==(idx==1),"changed sign")
                    layout()
                    total+=1
                page.close()
            print(total,"view and state checks")
        finally:browser.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preview",action="store_true")
    validate(p.parse_args().preview)
