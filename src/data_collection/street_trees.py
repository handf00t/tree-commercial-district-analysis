"""가로수 데이터 수집 모듈.

서울시 가로수 위치 정보 (GeoInfoOfRoadsideTreeW, WGS84 좌표계).
- XML 형식 API, 구별 조회 필요
- 참고: seoul-shade-analysis 프로젝트의 seoul_trees_unified.py
"""

import json
import logging
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from config.settings import SEOUL_API_KEY, DATA_RAW

logger = logging.getLogger(__name__)

SAVE_DIR = DATA_RAW / "street_trees"
ENDPOINT = "GeoInfoOfRoadsideTreeW"
API_BASE = "http://openAPI.seoul.go.kr:8088"

DISTRICTS = [
    "종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구",
    "성북구", "강북구", "도봉구", "노원구", "은평구", "서대문구", "마포구",
    "양천구", "강서구", "구로구", "금천구", "영등포구", "동작구", "관악구",
    "서초구", "강남구", "송파구", "강동구",
]


def _fetch_xml(url: str) -> ET.Element | None:
    """API에서 XML 데이터 가져오기."""
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        result_code = root.find(".//RESULT/CODE")
        if result_code is not None and result_code.text != "INFO-000":
            msg = root.find(".//RESULT/MESSAGE")
            logger.warning("API 오류: %s - %s", result_code.text, msg.text if msg is not None else "")
            return None
        return root
    except (requests.RequestException, ET.ParseError) as e:
        logger.error("요청 실패: %s", e)
        return None


def _get_total_count(api_key: str, district: str) -> int:
    """구별 전체 데이터 개수 조회."""
    url = f"{API_BASE}/{api_key}/xml/{ENDPOINT}/1/1/{district}"
    root = _fetch_xml(url)
    if root is None:
        return 0
    total_elem = root.find(".//list_total_count")
    if total_elem is not None and total_elem.text:
        return int(total_elem.text)
    return 0


def _safe_text(element, tag: str, default: str = "") -> str:
    elem = element.find(tag)
    if elem is not None and elem.text is not None:
        return elem.text.strip()
    return default


def _safe_float(element, tag: str) -> float | None:
    elem = element.find(tag)
    if elem is not None and elem.text is not None and elem.text.strip():
        try:
            return float(elem.text.strip())
        except ValueError:
            return None
    return None


def collect_street_trees(api_key: str | None = None) -> pd.DataFrame:
    """가로수 데이터를 구별로 수집하여 DataFrame으로 반환."""
    api_key = api_key or SEOUL_API_KEY
    if not api_key:
        raise ValueError("API 키가 설정되지 않았습니다.")

    all_rows = []

    for district in DISTRICTS:
        total = _get_total_count(api_key, district)
        if total == 0:
            logger.info("  %s: 데이터 없음", district)
            continue

        logger.info("  %s: %d건 수집 시작", district, total)
        district_count = 0

        for start in range(1, total + 1, 1000):
            end = min(start + 999, total)
            url = f"{API_BASE}/{api_key}/xml/{ENDPOINT}/{start}/{end}/{district}"

            root = _fetch_xml(url)
            if root is None:
                continue

            for row in root.findall(".//row"):
                lon = _safe_float(row, "LOT")
                lat = _safe_float(row, "LAT")
                if lon is None or lat is None:
                    continue

                all_rows.append({
                    "GU_NM": _safe_text(row, "GU_NM") or district,
                    "TREE_NM": _safe_text(row, "TREE_NM", "미상"),
                    "LOT": lon,
                    "LAT": lat,
                    "THT_HGT": _safe_float(row, "THT_HGT"),
                    "BHT_DMM": _safe_float(row, "BHT_DMM"),
                    "ASCTL_BRETH": _safe_float(row, "ASCTL_BRETH"),
                    "PSTN": _safe_text(row, "PSTN"),
                    "OBJECTID": _safe_text(row, "OBJECTID"),
                })
                district_count += 1

            time.sleep(0.2)

        logger.info("    → %d건 완료", district_count)

    df = pd.DataFrame(all_rows)

    # 저장
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    filepath = SAVE_DIR / "street_trees.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    logger.info("가로수 수집 완료: %d건 → %s", len(df), filepath)

    return df


def load_street_trees() -> pd.DataFrame:
    """이미 수집된 가로수 데이터를 로드."""
    filepath = SAVE_DIR / "street_trees.json"
    if not filepath.exists():
        raise FileNotFoundError(f"가로수 데이터 없음: {filepath}. collect_street_trees()를 먼저 실행하세요.")
    return pd.read_json(filepath, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df = collect_street_trees()
    print(f"가로수 수집 완료: {len(df)}건")
    print(df.head())
