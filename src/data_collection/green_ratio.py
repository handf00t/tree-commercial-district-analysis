"""녹지율 데이터 수집 모듈.

서울시 녹지현황 (Dataset 368) — 자치구별 녹지 면적 통계.
이 데이터셋은 통계 데이터로, 파일 다운로드 방식으로 수집.
API 서비스가 제공되지 않을 경우 CSV 수동 배치 안내.
"""

import logging
from pathlib import Path

import pandas as pd

from config.settings import DATA_RAW

logger = logging.getLogger(__name__)

SAVE_DIR = DATA_RAW / "green_ratio"


def load_green_ratio(filepath: str | Path | None = None) -> pd.DataFrame:
    """녹지율 데이터를 로드.

    녹지현황 데이터는 서울 열린데이터에서 파일 다운로드 형태로 제공됩니다.
    data/raw/green_ratio/ 디렉토리에 CSV 또는 Excel 파일을 배치한 후 사용하세요.

    다운로드: https://data.seoul.go.kr/dataList/368/S/2/datasetView.do
    """
    if filepath is None:
        # 디렉토리 내 CSV 또는 Excel 파일 자동 탐색
        save_dir = Path(SAVE_DIR)
        candidates = list(save_dir.glob("*.csv")) + list(save_dir.glob("*.xlsx"))
        if not candidates:
            raise FileNotFoundError(
                f"녹지율 데이터 없음: {save_dir}\n"
                "다음 URL에서 다운로드 후 해당 디렉토리에 배치하세요:\n"
                "https://data.seoul.go.kr/dataList/368/S/2/datasetView.do"
            )
        filepath = candidates[0]
        logger.info("녹지율 파일 자동 탐지: %s", filepath)

    filepath = Path(filepath)
    if filepath.suffix == ".csv":
        df = pd.read_csv(filepath, encoding="utf-8")
    elif filepath.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(filepath)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {filepath.suffix}")

    logger.info("녹지율 데이터 로드: %d건, 컬럼=%s", len(df), list(df.columns))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        df = load_green_ratio()
        print(f"녹지율 로드 완료: {len(df)}건")
        print(df.head())
    except FileNotFoundError as e:
        print(e)
