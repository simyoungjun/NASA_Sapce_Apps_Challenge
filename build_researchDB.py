import requests
from bs4 import BeautifulSoup
import time
import os
import json
import shutil
from typing import List, Tuple

def clear_directory(path: str):
    """
    폴더가 존재하면 그 내용을 모두 삭제하고, 없으면 새로 생성합니다.
    """
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)

def fetch_html(url: str) -> str:
    """
    지정된 URL에서 HTML을 가져옵니다. 타임아웃을 60초로 설정합니다.
    """
    resp = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=60)
    resp.raise_for_status()
    return resp.text

def parse_pmc_article(html: str) -> dict:
    """
    HTML에서 논문 정보를 추출합니다.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "header", "footer", "nav", "aside"]):
        tag.decompose()
    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""
    authors = []
    author_tags = soup.find_all('span', class_=['name', 'western'])
    for tag in author_tags:
        author_name = tag.get_text(strip=True)
        if author_name and author_name not in authors:
            authors.append(author_name)
    abstract = ""
    abs_div = soup.find(id="abstract") or soup.find(class_="abstract")
    if abs_div:
        abstract = abs_div.get_text(separator=" ", strip=True)
    sections = {}
    for h2 in soup.find_all("h2"):
        sec_title = h2.get_text(strip=True)
        if 'references' in sec_title.lower() or 'bibliography' in sec_title.lower():
            continue
        content = []
        sib = h2.next_sibling
        while sib:
            if hasattr(sib, "name") and sib.name == "h2":
                break
            if isinstance(sib, str):
                content.append(sib.strip())
            elif hasattr(sib, "get_text"):
                content.append(sib.get_text(strip=True))
            sib = sib.next_sibling
        sections[sec_title] = "\n".join([c for c in content if c])
    references_list = []
    ref_container = soup.find(id="ref-list") or soup.find(class_="ref-list") or soup.find(class_="references") or soup.find('section', class_=lambda c: c and 'references' in c.lower())
    if ref_container:
        for li_tag in ref_container.find_all('li'):
            cite_tag = li_tag.find('cite')
            if cite_tag:
                references_list.append(cite_tag.get_text(strip=True))
    references = "\n".join(references_list)
    return {"title": title, "authors": authors, "abstract": abstract, "sections": sections, "references": references}

def process_pmc_urls_with_error_tracking(url_list: List[str], out_dir: str = "parsed_pmc", delay: float = 2.0) -> Tuple[List[str], List[str]]:
    """
    URL 리스트를 스크래핑하고 오류가 발생한 URL을 추적합니다.
    """
    clear_directory(out_dir)
    successful_urls = []
    failed_urls = []
    
    for i, url in enumerate(url_list):
        print(f"({i+1}/{len(url_list)}) Fetching {url}")
        try:
            html = fetch_html(url)
            article = parse_pmc_article(html)
            
            name = url.rstrip("/").split("/")[-1]
            fname = os.path.join(out_dir, name + ".json")
            
            with open(fname, "w", encoding="utf-8") as f:
                json.dump(article, f, ensure_ascii=False, indent=2)
            
            print(f"  Saved -> {fname}")
            successful_urls.append(url)
            
        except Exception as e:
            print(f"  Error: {e} -> {url}")
            failed_urls.append(url)
            
        time.sleep(delay)
        
    return successful_urls, failed_urls

# --- 메인 실행 로직 ---

# 여기에 오류가 발생한 URL 리스트를 직접 붙여넣으세요.
url_list_to_retry = [
    # '오류난 URL 1',
    # '오류난 URL 2',
    # ...
]

if url_list_to_retry:
    print("--- 오류난 논문 재시도 시작 ---")
    successful_urls, failed_urls = process_pmc_urls_with_error_tracking(url_list_to_retry, out_dir="retried_pmc", delay=5.0)

    print("\n--- 재시도 결과 ---")
    print(f"재시도 성공 논문: {len(successful_urls)}개")
    print(f"재시도 실패 논문: {len(failed_urls)}개")

    if failed_urls:
        print("\n최종 실패 URL:")
        for url in failed_urls:
            print(url)
else:
    print("재시도할 URL 리스트가 비어있습니다.")