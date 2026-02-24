"""상권 데이터 수집 모듈.

서울시 우리마을가게 상권분석서비스 데이터:
- 상권 영역: TbgisTrdarRelm (전체)
- 점포 현황: VwsmTrdarStorQq (분기별)
- 추정 매출: VwsmTrdarSelngQq (분기별)
- 유동인구: VwsmTrdarFlpopQq (분기별)

전체 200만건+ 이므로 최근 4분기만 필터링하여 수집.
최신→과거 순 정렬이므로 처음부터 순차 수집 후 대상 분기 이전 도달 시 중단.
"""

import json
import logging
from typing import NamedTuple

import pandas as pd

from config.settings import DATA_RAW, SERVICES, SEOUL_API_KEY, SEOUL_API_BASE, API_BATCH_SIZE
from src.data_collection.api_client import SeoulOpenDataClient

logger = logging.getLogger(__name__)

SAVE_DIR = DATA_RAW / "commercial_districts"

# 수집 대상: 2024년 전체 (4분기) — 계절별 비교분석 가능
TARGET_QUARTERS = {"20241", "20242", "20243", "20244"}


class CommercialData(NamedTuple):
    """상권 데이터 묶음."""
    area: pd.DataFrame       # 상권 영역
    stores: pd.DataFrame     # 점포 현황
    sales: pd.DataFrame      # 추정 매출
    population: pd.DataFrame  # 유동인구


def _find_start_offset(
    api_key: str,
    service: str,
    target_quarter: str,
    total: int,
) -> int:
    """이진탐색으로 대상 분기가 시작되는 오프셋을 찾는다 (과거→최신 정렬 API용)."""
    import requests

    lo, hi = 1, total
    while lo < hi:
        mid = (lo + hi) // 2
        url = f"{SEOUL_API_BASE}/{api_key}/json/{service}/{mid}/{mid}/"
        try:
            resp = requests.get(url, timeout=30)
            data = resp.json()
            rows = data.get(service, {}).get("row", [])
            if rows:
                q = str(rows[0].get("STDR_YYQU_CD", ""))
                if q < target_quarter:
                    lo = mid + 1
                else:
                    hi = mid
            else:
                lo = mid + 1
        except Exception:
            lo = mid + 1
    return lo


def _fetch_year_data(
    client: SeoulOpenDataClient,
    service: str,
    target_quarters: set[str],
    filename: str,
) -> pd.DataFrame:
    """분기별 데이터를 수집하되 대상 분기만 필터링.

    API별 정렬 순서가 다를 수 있음:
    - 최신→과거: 처음부터 수집, 대상 이전 분기 도달 시 중단
    - 과거→최신: 이진탐색으로 시작 위치 찾은 뒤 끝까지 수집
    - 소규모 데이터: 전체 스캔
    """
    import time
    import requests

    api_key = client.api_key
    batch_size = API_BATCH_SIZE
    min_target = min(target_quarters)
    max_target = max(target_quarters)

    # 1) 전체 건수 및 정렬 순서 파악
    url = f"{SEOUL_API_BASE}/{api_key}/json/{service}/1/1/"
    try:
        resp = requests.get(url, timeout=30)
        first_data = resp.json().get(service, {})
        total = first_data.get("list_total_count", 0)
        first_q = str(first_data.get("row", [{}])[0].get("STDR_YYQU_CD", ""))
    except Exception as e:
        logger.error("첫 배치 조회 실패: %s", e)
        return pd.DataFrame()

    if total == 0:
        logger.warning("%s: 데이터 없음", service)
        return pd.DataFrame()

    logger.info("%s: 총 %d건, 첫 분기=%s", service, total, first_q)

    # 2) 시작 위치 결정
    SMALL_THRESHOLD = 100_000  # 이하면 전체 스캔
    if total <= SMALL_THRESHOLD:
        start_offset = 1
        logger.info("소규모 데이터 → 전체 스캔")
    elif first_q >= min_target:
        start_offset = 1
        logger.info("최신→과거 정렬 → 처음부터 수집")
    else:
        logger.info("과거→최신 정렬 → 이진탐색으로 시작 위치 탐색")
        start_offset = _find_start_offset(api_key, service, min_target, total)
        logger.info("시작 오프셋: %d (전체 %d 중 %.0f%% 스킵)",
                     start_offset, total, (start_offset - 1) / total * 100)

    # 3) 수집
    all_rows: list[dict] = []
    start = start_offset
    seen_quarters: set[str] = set()
    consecutive_empty = 0

    while True:
        end = start + batch_size - 1
        url = f"{SEOUL_API_BASE}/{api_key}/json/{service}/{start}/{end}/"
        logger.info("요청: %s [%d-%d]", service, start, end)

        try:
            resp = requests.get(url, timeout=30)
            data = resp.json()
        except Exception as e:
            logger.error("요청 실패: %s", e)
            break

        service_data = data.get(service, {})
        result = service_data.get("RESULT", {})
        code = result.get("CODE", "")

        if code == "INFO-200":
            break
        if code and code != "INFO-000":
            logger.error("API 오류: %s - %s", code, result.get("MESSAGE", ""))
            break

        rows = service_data.get("row", [])
        if not rows:
            break

        # 대상 분기 데이터만 필터링
        batch_match = 0
        for r in rows:
            q = str(r.get("STDR_YYQU_CD", ""))
            seen_quarters.add(q)
            if q in target_quarters:
                all_rows.append(r)
                batch_match += 1

        # 조기 중단 (최신→과거 API): 대상보다 오래된 분기만 나오면 중단
        batch_quarters = {str(r.get("STDR_YYQU_CD", "")) for r in rows}
        if all(q < min_target for q in batch_quarters) and first_q >= min_target:
            logger.info("대상 분기(%s) 이전 데이터 도달. 수집 중단.", min_target)
            break

        # 조기 중단 (과거→최신 API): 대상보다 최신 분기만 나오면 중단
        if all(q > max_target for q in batch_quarters) and first_q < min_target:
            logger.info("대상 분기(%s) 이후 데이터 도달. 수집 중단.", max_target)
            break

        # 매치 없는 배치가 연속 10회면 중단 (안전장치)
        if batch_match == 0:
            consecutive_empty += 1
            if consecutive_empty >= 10 and all_rows:
                logger.info("연속 %d배치 매치 없음. 수집 중단.", consecutive_empty)
                break
        else:
            consecutive_empty = 0

        logger.info("수집: %d건 (배치 +%d), 진행 %d/%d",
                     len(all_rows), batch_match, min(end, total), total)

        if start + batch_size > total:
            break

        start += batch_size
        time.sleep(0.2)

    # 저장
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    filepath = SAVE_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame(all_rows)
    collected_quarters = sorted(df["STDR_YYQU_CD"].unique()) if "STDR_YYQU_CD" in df.columns else []
    logger.info("%s 수집 완료: %d건 (분기: %s) → %s",
                service, len(df), collected_quarters, filepath)
    return df


def collect_commercial_area(client: SeoulOpenDataClient) -> pd.DataFrame:
    """상권 영역 데이터 수집 (전체, 분기 무관)."""
    service = SERVICES["commercial_area"]
    filepath = client.fetch_and_save(service, SAVE_DIR, "commercial_area.json")
    df = pd.read_json(filepath, encoding="utf-8")
    logger.info("상권 영역: %d건", len(df))
    return df


def collect_commercial_stores(client: SeoulOpenDataClient, quarters: set[str] = TARGET_QUARTERS) -> pd.DataFrame:
    """점포 현황 데이터 수집 (대상 분기)."""
    return _fetch_year_data(client, SERVICES["commercial_store"], quarters, "commercial_stores.json")


def collect_commercial_sales(client: SeoulOpenDataClient, quarters: set[str] = TARGET_QUARTERS) -> pd.DataFrame:
    """추정 매출 데이터 수집 (대상 분기)."""
    return _fetch_year_data(client, SERVICES["commercial_sales"], quarters, "commercial_sales.json")


def collect_commercial_population(client: SeoulOpenDataClient, quarters: set[str] = TARGET_QUARTERS) -> pd.DataFrame:
    """유동인구 데이터 수집 (대상 분기)."""
    return _fetch_year_data(client, SERVICES["commercial_pop"], quarters, "commercial_population.json")


def collect_all_commercial(
    client: SeoulOpenDataClient | None = None,
    quarters: set[str] = TARGET_QUARTERS,
) -> CommercialData:
    """상권 관련 전체 데이터 수집 (최근 4분기: 2024Q4~2025Q3)."""
    client = client or SeoulOpenDataClient()
    logger.info("수집 대상 분기: %s", sorted(quarters))

    area = collect_commercial_area(client)
    stores = collect_commercial_stores(client, quarters)
    sales = collect_commercial_sales(client, quarters)
    population = collect_commercial_population(client, quarters)

    return CommercialData(area=area, stores=stores, sales=sales, population=population)


def load_commercial_area() -> pd.DataFrame:
    filepath = SAVE_DIR / "commercial_area.json"
    if not filepath.exists():
        raise FileNotFoundError(f"상권 영역 데이터 없음: {filepath}")
    return pd.read_json(filepath, encoding="utf-8")


def _load_csv_or_json(csv_name: str, json_name: str, label: str) -> pd.DataFrame:
    """CSV(한글 컬럼) 또는 JSON(영문 컬럼) 파일을 로드. CSV 우선."""
    csv_path = SAVE_DIR / csv_name
    json_path = SAVE_DIR / json_name
    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding="euc-kr")
        # 한글 → 영문 컬럼명 매핑 (주요 공통 컬럼)
        rename_map = {
            "기준_년분기_코드": "STDR_YYQU_CD",
            "상권_구분_코드": "TRDAR_SE_CD",
            "상권_구분_코드_명": "TRDAR_SE_CD_NM",
            "상권_코드": "TRDAR_CD",
            "상권_코드_명": "TRDAR_CD_NM",
            "서비스_업종_코드": "SVC_INDUTY_CD",
            "서비스_업종_코드_명": "SVC_INDUTY_CD_NM",
        }
        df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)
        logger.info("%s: CSV 로드 %d건 (%s)", label, len(df), csv_path.name)
        return df
    if json_path.exists():
        df = pd.read_json(json_path, encoding="utf-8")
        logger.info("%s: JSON 로드 %d건 (%s)", label, len(df), json_path.name)
        return df
    raise FileNotFoundError(f"{label} 데이터 없음: {csv_path} 또는 {json_path}")


def load_commercial_stores() -> pd.DataFrame:
    return _load_csv_or_json("stores_2024.csv", "commercial_stores.json", "점포 현황")


def load_commercial_sales() -> pd.DataFrame:
    return _load_csv_or_json("sales_2024.csv", "commercial_sales.json", "추정 매출")


def load_commercial_population() -> pd.DataFrame:
    filepath = SAVE_DIR / "commercial_population.json"
    if not filepath.exists():
        raise FileNotFoundError(f"유동인구 데이터 없음: {filepath}")
    return pd.read_json(filepath, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    data = collect_all_commercial()
    print(f"상권 영역: {len(data.area)}건")
    print(f"점포 현황: {len(data.stores)}건")
    print(f"추정 매출: {len(data.sales)}건")
    print(f"유동인구: {len(data.population)}건")
