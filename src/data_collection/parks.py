"""공원 수목 데이터 수집 모듈.

서울시 공원/사유지 수목 (GeoInfoParkAndPrivateLandWGS, WGS84 좌표계).
- XML 형식 API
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

SAVE_DIR = DATA_RAW / "parks"
ENDPOINT = "GeoInfoParkAndPrivateLandWGS"
API_BASE = "http://openAPI.seoul.go.kr:8088"


def _fetch_xml(url: str) -> ET.Element | None:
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


def collect_park_trees(api_key: str | None = None) -> pd.DataFrame:
    """공원/사유지 수목 데이터 수집."""
    api_key = api_key or SEOUL_API_KEY
    if not api_key:
        raise ValueError("API 키가 설정되지 않았습니다.")

    # 전체 건수 확인
    url = f"{API_BASE}/{api_key}/xml/{ENDPOINT}/1/1"
    root = _fetch_xml(url)
    total = 0
    if root is not None:
        total_elem = root.find(".//list_total_count")
        if total_elem is not None and total_elem.text:
            total = int(total_elem.text)

    if total == 0:
        logger.warning("공원수목 데이터가 없습니다.")
        return pd.DataFrame()

    logger.info("공원수목: 총 %d건 수집 시작", total)
    all_rows = []

    for start in range(1, total + 1, 1000):
        end = min(start + 999, total)
        url = f"{API_BASE}/{api_key}/xml/{ENDPOINT}/{start}/{end}"

        root = _fetch_xml(url)
        if root is None:
            continue

        batch_count = 0
        for row in root.findall(".//row"):
            lon = _safe_float(row, "LOT")
            lat = _safe_float(row, "LAT")
            if lon is None or lat is None:
                continue

            all_rows.append({
                "GU_NM": _safe_text(row, "GU_NM"),
                "DONG": _safe_text(row, "DONG"),
                "TREE_NM": _safe_text(row, "TREE_NM", "미상"),
                "LOT": lon,
                "LAT": lat,
                "THT_HGT": _safe_float(row, "THT_HGT"),
                "BHT_DMM": _safe_float(row, "BHT_DMM"),
                "ASCTL_BRETH": _safe_float(row, "ASCTL_BRETH"),
                "PSTN": _safe_text(row, "PSTN"),
                "OBJECTID": _safe_text(row, "OBJECTID"),
            })
            batch_count += 1

        progress = min(end / total * 100, 100)
        logger.info("  배치 %d~%d: %d건 (%.1f%%)", start, end, batch_count, progress)
        time.sleep(0.3)

    df = pd.DataFrame(all_rows)

    # 저장
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    filepath = SAVE_DIR / "park_trees.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    logger.info("공원수목 수집 완료: %d건 → %s", len(df), filepath)

    return df


def load_park_trees() -> pd.DataFrame:
    """이미 수집된 공원수목 데이터를 로드."""
    filepath = SAVE_DIR / "park_trees.json"
    if not filepath.exists():
        raise FileNotFoundError(f"공원수목 데이터 없음: {filepath}. collect_park_trees()를 먼저 실행하세요.")
    return pd.read_json(filepath, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df = collect_park_trees()
    print(f"공원수목 수집 완료: {len(df)}건")
    print(df.head())
