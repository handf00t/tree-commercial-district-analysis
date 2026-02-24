"""서울 열린데이터광장 공통 API 클라이언트.

페이지네이션, 에러 처리, 재시도 로직을 포함한 베이스 클라이언트.
"""

import time
import json
import logging
from pathlib import Path

import requests

from config.settings import SEOUL_API_KEY, SEOUL_API_BASE, API_BATCH_SIZE, DATA_RAW

logger = logging.getLogger(__name__)


class SeoulOpenDataClient:
    """서울 열린데이터광장 API 클라이언트."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or SEOUL_API_KEY
        if not self.api_key:
            raise ValueError(
                "API 키가 설정되지 않았습니다. "
                ".env 파일에 SEOUL_API_KEY를 설정하거나 직접 전달하세요."
            )

    def _build_url(self, service: str, start: int, end: int) -> str:
        return f"{SEOUL_API_BASE}/{self.api_key}/json/{service}/{start}/{end}/"

    def _request_with_retry(
        self, url: str, max_retries: int = 3, backoff: float = 1.0
    ) -> dict:
        """지수 백오프 재시도를 포함한 HTTP GET 요청."""
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, json.JSONDecodeError) as e:
                if attempt == max_retries - 1:
                    raise
                wait = backoff * (2 ** attempt)
                logger.warning(
                    "요청 실패 (시도 %d/%d): %s — %.1f초 후 재시도",
                    attempt + 1, max_retries, e, wait,
                )
                time.sleep(wait)
        return {}  # unreachable

    def fetch_all(
        self,
        service: str,
        batch_size: int = API_BATCH_SIZE,
    ) -> list[dict]:
        """서비스의 전체 데이터를 페이지네이션으로 수집.

        Returns:
            전체 레코드 리스트 (각 레코드는 dict).
        """
        all_rows: list[dict] = []
        start = 1

        while True:
            end = start + batch_size - 1
            url = self._build_url(service, start, end)
            logger.info("요청: %s [%d-%d]", service, start, end)

            data = self._request_with_retry(url)

            # 서울 API 응답 구조: { "SERVICE_NAME": { "list_total_count": N, "RESULT": {...}, "row": [...] } }
            service_data = data.get(service, {})

            # 에러 체크
            result = service_data.get("RESULT", {})
            code = result.get("CODE", "")
            if code == "INFO-200":  # 데이터 없음
                logger.info("데이터 끝 도달: %s (총 %d건)", service, len(all_rows))
                break
            if code and code != "INFO-000":
                msg = result.get("MESSAGE", "알 수 없는 오류")
                raise RuntimeError(f"API 오류 [{code}]: {msg}")

            rows = service_data.get("row", [])
            if not rows:
                break

            all_rows.extend(rows)

            total = service_data.get("list_total_count", 0)
            logger.info("수집: %d / %d건", len(all_rows), total)

            if len(all_rows) >= total:
                break

            start += batch_size
            time.sleep(0.2)  # API 부하 방지

        logger.info("수집 완료: %s → 총 %d건", service, len(all_rows))
        return all_rows

    def fetch_and_save(
        self,
        service: str,
        save_dir: str | Path,
        filename: str | None = None,
    ) -> Path:
        """데이터 수집 후 JSON 파일로 저장.

        Returns:
            저장된 파일 경로.
        """
        rows = self.fetch_all(service)

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        fname = filename or f"{service}.json"
        filepath = save_path / fname

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

        logger.info("저장: %s (%d건)", filepath, len(rows))
        return filepath
