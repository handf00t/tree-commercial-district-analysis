# 서울시 나무와 상권 매출의 상관관계 분석

> 서울시 43만 그루의 나무(가로수 + 비가로 녹지 수목) 위치 데이터와 1,650개 상권의 매출 데이터를 결합하여, 나무가 많은 지역에서 상권 매출이 실제로 높은지를 통계적으로 검증한 공간 데이터 분석 프로젝트입니다.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-0.14+-139C5A)
![SciPy](https://img.shields.io/badge/SciPy-1.11+-8CAAE6?logo=scipy&logoColor=white)

---

## 주요 발견사항

- **비가로 녹지 수목 500m 이내 많을수록 카페/주점 매출이 높다** -- 골목상권 기준 Spearman rho = 0.095 (p < 0.025), 주점은 상위 사분위(Q4) 매출이 하위(Q1) 대비 1.61배. 단, 131개 주요 공원 위치로 검증한 결과 **공원 유무 자체는 비유의** -- 공원뿐 아니라 아파트·학교 등 비가로 녹지 전반이 효과의 원천
- **수관폭(캐노피 크기)이 나무 수보다 강력한 예측변수** -- 나무 수가 비슷해도 수관폭이 넓으면 점포당 매출이 최대 2.42배 차이. 나무 수 기준에서는 비유의였던 음식점까지 전 업종에서 유의 (p < 0.001)
- **벚나무 50그루 이상 상권의 카페 매출은 봄에 +26.4% 상승** -- 벚나무가 없는 상권은 +4.6%에 그쳐, 21.8%p 차이 확인. 반면 가을 단풍/은행나무 효과는 비유의
- **여름 그늘 효과는 매출 절대액에서 미확인** -- 4개 분기 상관계수가 거의 동일하여 연중 구조적 효과로 판단. 단, 구매전환율(인당 매출)로 보면 **수관폭이 작은 발달상권에서 여름 전환율이 상대적으로 상승** (ρ=-0.170, p=0.008)

---

## 분석 개요

**분석 대상**: 서울시 25개 자치구, 1,650개 상권 (2024년 1~4분기)

상권 중심점 반경 500m 이내의 가로수/공원수목을 집계한 뒤, Spearman 순위상관, 편상관분석(면적/점포수 통제), OLS 다중회귀를 수행했습니다. 상권유형별(골목/발달/전통시장), 업종별(10개 세부업종), 계절별(분기), 수종별(벚나무/은행나무) 서브그룹 분석을 병행하여, 어떤 조건에서 나무-매출 관계가 유의한지를 검증했습니다.

인과 방향 검증을 위해 점포 수 통제 편상관, 사분위별 점포당 매출 비교 등을 추가로 수행하여 "상권 발달 효과"와 "환경 효과"를 분리하고자 했습니다.

---

## 데이터 출처

| 데이터 | 출처 | 건수 | 비고 |
|--------|------|------|------|
| 가로수 위치 | [서울 열린데이터 API (OA-1325)](https://data.seoul.go.kr/) | 256,186건 | 수종, 수관폭, 수고 포함 |
| 비가로 수목 위치 | [서울 열린데이터 API (OA-15551)](https://data.seoul.go.kr/) | 178,378건 | 공원+아파트+학교+사유지 수목 |
| 공원 정보 | [서울 열린데이터 API (OA-394)](https://data.seoul.go.kr/) | 131개 주요 공원 | 공원 근접성 분석용 |
| 상권 영역 | [서울 열린데이터 API (OA-15560)](https://data.seoul.go.kr/) | 1,650개 상권 | 폴리곤 좌표 포함 |
| 점포 현황 | [data.seoul.go.kr](https://data.seoul.go.kr/) | 306,889건 | 2024년 전체, CSV |
| 추정 매출 | [data.seoul.go.kr](https://data.seoul.go.kr/) | 87,179건 | 2024년 전체, CSV |
| 유동인구 | [서울 열린데이터 API (OA-15568)](https://data.seoul.go.kr/) | 6,595건 | 2024년 전체 |

> 데이터 파일은 용량 문제로 저장소에 포함되어 있지 않습니다. 위 링크에서 직접 다운로드하거나, `python main.py` 실행 시 API를 통해 자동 수집됩니다.

---

## 프로젝트 구조

```
tree-commercial-district-analysis/
├── main.py                          # 전체 파이프라인 (수집 -> 전처리 -> 분석 -> 시각화)
├── config/
│   └── settings.py                  # API 키, 좌표계, 경로 상수
├── src/
│   ├── data_collection/
│   │   ├── api_client.py            # 서울 열린데이터 API 클라이언트
│   │   ├── street_trees.py          # 가로수 데이터 수집
│   │   ├── parks.py                 # 공원 수목 데이터 수집
│   │   ├── commercial.py            # 상권/매출/유동인구 수집
│   │   └── green_ratio.py           # 녹지율 데이터 수집
│   ├── preprocessing/
│   │   ├── clean.py                 # 데이터 정제 (이상치, 결측치)
│   │   ├── spatial.py               # 공간 연산 (버퍼, 집계, CRS 변환)
│   │   └── merge.py                 # 나무-상권 데이터 병합
│   ├── analysis/
│   │   ├── correlation.py           # 상관분석, 편상관분석
│   │   ├── regression.py            # 회귀분석, VIF 진단
│   │   └── spatial_stats.py         # 공간통계 분석
│   └── visualization/
│       ├── charts.py                # 통계 차트 (산점도, 히트맵, 박스플롯)
│       └── maps.py                  # 지도 시각화
├── scripts/
│   ├── conversion_analysis.py       # 수관폭-매출 전환 분석
│   └── txn_conversion_analysis.py   # 건당 매출 전환 분석
├── notebooks/
│   └── analysis_walkthrough.ipynb   # 분석 전체 과정 워크스루
├── output/
│   ├── analysis_report.md           # 분석 보고서 전문
│   └── figures/                     # 시각화 결과물
├── data/
│   ├── raw/                         # 원본 데이터 (gitignore)
│   └── processed/                   # 전처리 완료 데이터 (gitignore)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 실행 방법

### 1. 환경 설정

```bash
git clone https://github.com/your-username/tree-commercial-district-analysis.git
cd tree-commercial-district-analysis

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. API 키 설정

[서울 열린데이터광장](https://data.seoul.go.kr/)에서 회원가입 후 API 키를 발급받아 `.env` 파일에 등록합니다.

```bash
cp .env.example .env
# .env 파일을 열어 SEOUL_API_KEY 값을 입력
```

### 3. 파이프라인 실행

```bash
# 전체 파이프라인 (데이터 수집 -> 전처리 -> 분석 -> 시각화)
python main.py

# 개별 단계 실행
python -m src.data_collection.street_trees
python -m src.data_collection.parks
python -m src.data_collection.commercial
```

---

## 분석 결과 미리보기

### 상권유형 x 업종그룹 상관계수 히트맵

![상권유형별 업종그룹 히트맵](output/figures/heatmap_type_group.png)

### 골목상권 업종그룹별 공원수목 vs 매출 산점도

![골목상권 업종그룹별 산점도](output/figures/golmok_park_vs_sales_by_group.png)

### 공원수목 사분위별 매출 비교 (Q4/Q1 배율)

![Q4/Q1 매출 비율](output/figures/q4_q1_ratio_bar.png)

> 전체 분석 결과는 [분석 보고서](output/analysis_report.md)에서 확인할 수 있습니다.

---

## 기술 스택

| 분류 | 기술 |
|------|------|
| 데이터 처리 | Python, pandas, NumPy |
| 공간 분석 | GeoPandas, Shapely, PyProj |
| 통계 분석 | SciPy, statsmodels, pingouin |
| 공간 통계 | libpysal, esda, spreg |
| 시각화 | Matplotlib, Seaborn, Folium |
| API/IO | requests, python-dotenv, openpyxl |
| 좌표계 | WGS84 (EPSG:4326), UTM52N (EPSG:32652), Korea Central Belt (EPSG:5186) |

---

## 향후 과제

- **부동산 데이터 연계**: 공시지가/실거래가/임대료를 통제변수로 추가하여 수관폭의 입지 효과와 환경 효과를 정밀 분리
- **시계열 분석**: 연도별 나무 식재 전후 매출 변화 추적 (이중차분법, DID)
- **월별/일별 고해상도 분석**: 벚꽃 개화 2주간의 매출 효과 정밀 측정, 폭염일수와의 교호작용 분석
- **공간회귀모형**: Spatial Lag/Error Model을 적용하여 인접 상권 간 공간 자기상관 통제
- **추가 통제변수**: 인구밀도, 지하철역 거리, 소득수준을 포함한 다변량 회귀로 교란변수 통제 강화
