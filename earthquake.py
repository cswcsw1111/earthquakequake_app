import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import joblib
import warnings

# 스킷런 컬럼 이름 경고 메시지 숨기기
warnings.filterwarnings("ignore", category=UserWarning)

# 페이지 설정
st.set_page_config(page_title="지진 위험도 예측 지도", layout="wide")
st.title("🌍 지진 위험도 예측 및 지도 시각화")
st.caption("지도를 클릭하면 해당 위치의 위도와 경도가 자동으로 입력되며 위험도를 분석합니다.")

# 1. 데이터 및 모델 로드 (캐싱 처리)
@st.cache_data
def load_data_and_predict():
    # CSV 데이터 로드
    df = pd.read_csv("earthquake.csv")
    
    # 데이터셋에 'cluster' 열이 없는 경우, .pkl 모델을 사용해 예측 수행
    if 'cluster' not in df.columns:
        try:
            # 모델과 스케일러 불러오기
            model = joblib.load("earthquake.pkl")
            scaler = joblib.load("scaler.pkl")
            
            # [수정 포인트] StandardScaler가 요구하는 3개의 특성(Features)만 선택합니다.
            # 주피터 노트북에서 scaler.fit()할 때 사용한 컬럼 순서에 맞춰 구성해야 합니다.
            # 일반적인 순서인 ['위도', '경도', '규모']를 먼저 시도합니다.
            X = df[['위도', '경도', '규모']] 
            
            # .values를 사용해 이름 불일치 에러를 방지하고 3개의 특성값만 스케일러에 전달합니다.
            X_scaled = scaler.transform(X.values)
            df['cluster'] = model.predict(X_scaled)
            
        except Exception as e:
            st.error(f"모델 파일(.pkl)을 로드하여 예측하는 중 에러가 발생했습니다: {e}")
            st.info("💡 만약 값이 이상하게 나오거나 에러가 지속되면, X = df[['위도', '경도', '규모']]의 순서를 [['경도', '위도', '규모']] 등으로 바꾸어 보세요.")
            st.stop()
            
    return df

# 데이터 준비
try:
    df_new = load_data_and_predict()
except Exception as e:
    st.error(f"데이터 파일을 불러오지 못했습니다: {e}")
    st.stop()

# 위험도 딕셔너리 및 색상 설정
risk_dict = {0: '높음', 1: '낮음', 2: '중간'}
colors = {0: 'red', 1: 'blue', 2: 'green'}

# 2. 세션 상태를 이용해 클릭한 위도/경도 저장 (초기값 설정)
if 'clicked_lat' not in st.session_state:
    st.session_state['clicked_lat'] = 33.0
if 'clicked_lon' not in st.session_state:
    st.session_state['clicked_lon'] = 124.0

# ----------------- UI 레이아웃 분할 -----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🗺️ 지도에서 위치 선택")
    
    # 기본 지도 생성 (현재 선택된 위경도 중심)
    m = folium.Map(location=[st.session_state['clicked_lat'], st.session_state['clicked_lon']], zoom_start=5)
    
    # 기존 데이터 샘플링 시각화 (성능을 위해 2000개 샘플링)
    sample_size = min(len(df_new), 600)
    df_sample = df_new.sample(sample_size, random_state=42)
    
    for _, row in df_sample.iterrows():
        folium.CircleMarker(
            location=[row['위도'], row['경도']],
            radius=3,
            color=colors.get(row['cluster'], 'gray'),
            fill=True,
            fill_color=colors.get(row['cluster'], 'gray'),
            fill_opacity=0.6
        ).add_to(m)
        
    # 사용자가 클릭한 위치에 별 모양 마커 표시
    folium.Marker(
        location=[st.session_state['clicked_lat'], st.session_state['clicked_lon']],
        icon=folium.Icon(color='black', icon='star'),
        popup="선택된 위치"
    ).add_to(m)
    
    # 지도 출력 및 클릭 이벤트 감지
    map_data = st_folium(m, width=800, height=550, key="folium_map")
    
    # 지도를 클릭했을 때 좌표가 바뀌었다면 세션 상태 업데이트 후 새로고침
    if map_data and map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        if st.session_state['clicked_lat'] != clicked["lat"] or st.session_state['clicked_lon'] != clicked["lng"]:
            st.session_state['clicked_lat'] = clicked["lat"]
            st.session_state['clicked_lon'] = clicked["lng"]
            st.rerun()

with col2:
    st.subheader("📊 입력 및 분석 결과")
    
    # 지도 클릭 시 좌표가 자동으로 입력창에 반영됨 (수동 입력/조정 가능)
    lat = st.number_input("위도 입력 :", value=float(st.session_state['clicked_lat']), format="%.6f")
    lon = st.number_input("경도 입력 :", value=float(st.session_state['clicked_lon']), format="%.6f")
    
    st.markdown("---")
    
    # 3. 입력 좌표 주변(±5 범위)의 지진 데이터 필터링
    near_df = df_new[
        (df_new['위도'] >= lat - 5) & (df_new['위도'] <= lat + 5) & 
        (df_new['경도'] >= lon - 5) & (df_new['경도'] <= lon + 5)
    ]
    
    if not near_df.empty:
        # 주변 군집의 비율 계산 및 가장 빈도가 높은 군집 추출
        cluster_ratio = near_df['cluster'].value_counts(normalize=True)
        main_cluster = cluster_ratio.idxmax()
        result_risk = risk_dict.get(main_cluster, '알 수 없음')
        
        # 위험도 결과에 따른 시각적 알림창 출력
        if main_cluster == 0:
            st.error(f"### 🚨 위험도: **{result_risk}**")
        elif main_cluster == 2:
            st.warning(f"### ⚠️ 위험도: **{result_risk}**")
        else:
            st.success(f"### ✅ 위험도: **{result_risk}**")
            
        st.info(f"선택한 반경 내 분석된 기존 지진 개수: {len(near_df)}개")
    else:
        st.info("ℹ️ 반경 5도 이내에 비교할 수 있는 기존 지진 데이터가 존재하지 않습니다.")