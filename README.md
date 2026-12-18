# GenAI: 사진·촬영 영상 → Isaac Sim 시뮬레이션 자산

휴대폰 촬영 영상이나 **사진 1장**(과자는 앞뒤 사진 2장)에서 물체의 3D 형상, 겉모습, 물성을 만들어 **Isaac Sim 5.1 자산**으로 내보낸다.

- **하나의 범용 파이프라인**으로 모든 물체를 처리한다. 물체 이름에 따라 갈라지는 코드나 하드코딩된 값은 없다.
- 물체에 대한 사전 정보(종류, 움직이는 부품, 재질)는 **VLM(Qwen3-VL-8B)에게 묻고**, 나머지(크기, 카메라, 두께, 관절)는 **측정한다**.

<p align="center"><img src="docs/media/hotel_room.gif" width="640"><br><sub>호텔방 장면: 사진 1장씩으로 만든 물건 5개를 한 장면에서 함께 시뮬레이션</sub></p>

## 목차
- [결과](#결과)
- [파이프라인 한눈에](#파이프라인-한눈에)
- [폴더 구성](#폴더-구성)
- [실행](#실행)
- [알려진 한계](#알려진-한계)
- 자세한 문서: [pipeline/README.md](pipeline/README.md)(도구별 역할) · [docs/PIPELINE.md](docs/PIPELINE.md)(단계별 코드 설명)

## 결과

그림을 누르면 원본 영상이 열린다. 변형 물체와 사진 1장 강체의 원본 영상은 위가 Isaac Sim, 아래가 같은 동작의 메쉬다.

### 호텔방 간소화 — 사진 1장 + 실측 크기·무게

| 매트리스 | 베개 | 솜이불 |
| :---: | :---: | :---: |
| [<img src="docs/media/mattress.gif" width="260">](results/hotel_mattress/mattress_sim_and_mesh.mp4) | [<img src="docs/media/pillow.gif" width="260">](results/hotel_pillow/pillow_sim_and_mesh.mp4) | [<img src="docs/media/comforter.gif" width="260">](results/hotel_comforter/down_comforter_sim_and_mesh.mp4) |
| 손으로 누름 · 40.2 kg | 2 kg 상자 3개를 올림 | 두 사람이 펼쳐 덮음 · 2.18 kg |
| **협탁** | **램프** | **장면** |
| [<img src="docs/media/nightstand.gif" width="260">](results/hotel_nightstand/nightstand_sim_and_mesh.mp4) | [<img src="docs/media/lamp.gif" width="260">](results/hotel_lamp/lamp_sim_and_mesh.mp4) | [<img src="docs/media/hotel_room.gif" width="260">](results/hotel_room/scene.mp4) |
| 360° 렌더 · 14.2 kg | 360° 렌더 · 4.2 kg | 사람이 매트리스 위를 뜀 |

### 변형 — 사진 1장

| 팸플릿 | 수첩 | 패딩 |
| :---: | :---: | :---: |
| [<img src="docs/media/pamphlet.gif" width="260">](results/pamphlet/pamphlet_sim_and_mesh.mp4) | [<img src="docs/media/notebook.gif" width="260">](results/notebook/notebook_sim_and_mesh.mp4) | [<img src="docs/media/jacket.gif" width="260">](results/jacket/padded_jacket_sim_and_mesh.mp4) |
| 막대에 걸침 ([흔들기](results/pamphlet/pamphlet_shake_sim_and_mesh.mp4)) | 속지를 한 장씩 넘김 | 들어 흔든 뒤 놓음 |

### 과자 — 앞뒤 사진 2장 (휴대폰, `pipeline/snack`)

| 포테이토 크리스프 | 크라운산도 | M&M |
| :---: | :---: | :---: |
| [<img src="docs/media/snack_potato_crisp.gif" width="260">](results/snack_potato_crisp/potato_crisp_render_360.mp4) | [<img src="docs/media/snack_crown_sando.gif" width="260">](results/snack_crown_sando/crown_sando_render_360.mp4) | [<img src="docs/media/snack_mms.gif" width="260">](results/snack_mms/mms_render_360.mp4) |
| 360° 렌더 · 85 × 66 × 10 mm · 15 g | 360° 렌더 · 79 × 66 × 20 mm · 20 g | 360° 렌더 · 84 × 59 × 6 mm · 14 g(VLM) |
| **포테이토 크리스프 누르기** | | |
| [<img src="docs/media/snack_potato_press.gif" width="260">](results/snack_potato_crisp/potato_crisp_press_sim_and_mesh.mp4) | | |
| 손가락이 공기층(2 mm)까지만 들어감 | | |

봉지 속 내용물은 VLM이 포장을 보고 판단한다. 포테이토 크리스프는 "크래커, 단단함, 4/5 채움"이라 공기층만큼만 눌린다. 크라운산도와 M&M은 "꽉 찬 단단한 내용물"이라 강체로 둔다. 가우시안(3DGS)은 결과 폴더의 `*_gaussians.ply`다.

### 범용(강체·관절) — 촬영 영상

| 노트북 | 로봇손 |
| :---: | :---: |
| [<img src="docs/media/laptop.gif" width="400">](results/laptop/laptop_demo_final.mp4) | [<img src="docs/media/robot_hand.gif" width="400">](results/robot_hand/robot_hand_demo_final.mp4) |
| 관절 물체 시연 ([360° 렌더](results/laptop/laptop_render_360.mp4)) | 관절 물체 시연 ([360° 렌더](results/robot_hand/robot_hand_render_360.mp4)) |
| **ZED 카메라 + 삼각대** | **Jetson Orin Nano** |
| [<img src="docs/media/zed_tripod.gif" width="400">](results/zed_tripod/zed_camera_on_a_tripod_demo_final.mp4) | [<img src="docs/media/jetson.gif" width="260">](results/jetson/jetson_orin_nano_render_360.mp4) |
| 관절 물체 시연 ([360° 렌더](results/zed_tripod/zed_camera_on_a_tripod_render_360.mp4)) | 360° 렌더 |

<details>
<summary><b>결과 파일 전체 목록</b> (메쉬 glb, 360° 렌더, 메쉬 회전 GIF)</summary>

| 물체 | 폴더 | 파일 |
| --- | --- | --- |
| 호텔방 장면 | [`hotel_room`](results/hotel_room) | `scene.mp4`, `scene_final.jpg` |
| 매트리스 · 베개 · 솜이불 | [`hotel_mattress`](results/hotel_mattress) · [`hotel_pillow`](results/hotel_pillow) · [`hotel_comforter`](results/hotel_comforter) | `*_sim_and_mesh.mp4`(위 Isaac, 아래 메쉬), `*_cloth_demo.mp4`(Isaac만), `*_mesh_deform.mp4`(메쉬만) |
| 협탁 · 램프 | [`hotel_nightstand`](results/hotel_nightstand) · [`hotel_lamp`](results/hotel_lamp) | `*_mesh_final.glb`, `*_render_360.mp4`, `*_sim_and_mesh.mp4`, `*_mesh_turntable.gif`, `*_mesh_8views.jpg` |
| 팸플릿 · 수첩 · 패딩 | [`pamphlet`](results/pamphlet) · [`notebook`](results/notebook) · [`jacket`](results/jacket) | `*_sim_and_mesh.mp4`, `*_cloth_demo.mp4`, `*_mesh_deform.mp4` |
| 과자 3개 | [`snack_potato_crisp`](results/snack_potato_crisp) · [`snack_crown_sando`](results/snack_crown_sando) · [`snack_mms`](results/snack_mms) | `*_mesh_final.glb`, `*_gaussians.ply`(3DGS), `*_render_360.mp4`, `*_gaussians_360.mp4`, `*_sim_and_mesh.mp4`, `*_mesh_turntable.gif`, `*_mesh_8views.jpg`, `potato_crisp_press_sim_and_mesh.mp4`(누르기) |
| 노트북 · 로봇손 · ZED · Jetson | [`laptop`](results/laptop) · [`robot_hand`](results/robot_hand) · [`zed_tripod`](results/zed_tripod) · [`jetson`](results/jetson) | `*_demo_final.mp4`, `*_render_360.mp4`, `*_mesh_final.glb`, `*_mesh_turntable.gif`, `*_mesh_8views.jpg` |

</details>

<details>
<summary><b>호텔방 입력</b> (사진 출처와 실측값)</summary>

입력 사진은 쇼핑몰 상품 사진이라 이 저장소에 넣지 않았다. 실측값은 상품 페이지 값이다.

| 물체 | 사진 출처 | 크기 | 무게 |
| --- | --- | --- | --- |
| 매트리스 | thebrick.com, Beautyrest Black Hotel Cornerstone Suite Queen | 1524 × 2019 × 318 mm | 40.2 kg |
| 베개 | macys.com, Hotel Collection Luxe Down Alternative Firm Density Pillow | 508 × 711 mm | VLM 추정 0.8 kg |
| 솜이불 | global.llbean.com, Box-Stitch Goose Down Comforter, Queen (펴 놓은 상품 사진) | 2235 × 2489 mm | 2.18 kg |
| 협탁 | macys.com, Amherst Nightstand | 610 × 406 × 660 mm | 14.2 kg |
| 램프 | macys.com 이불 사진 속 아크 램프 | 높이 622 mm (같은 모양 상품 lampsplus.com) | 4.2 kg (같은 모양 상품) |

</details>

<details>
<summary><b>과자 입력</b> (사진과 크기)</summary>

입력은 책상 위 과자를 휴대폰으로 앞뒤 한 번씩 찍은 사진이다. 이 저장소에는 넣지 않았다.

| 물체 | 긴 변 | 두께 | 무게 |
| --- | --- | --- | --- |
| 포테이토 크리스프 (Win2, BBQ) | 85 mm (짐작) | 10 mm (사진·웹 단서로 추정) | 15 g (포장 표기) |
| 크라운산도 딸기 낱개 | 79 mm (같은 사진에서 포테이토와 비교) | 20 mm (쿠키 지름 약 51 mm라 2개가 겹침) | 20 g (포장 표기) |
| M&M 밀크 초콜릿 14.5 g | 84 mm (같은 사진에서 포테이토와 비교) | 6 mm (AI 형상의 몸통) | VLM 추정 14 g |

</details>

## 파이프라인 한눈에

```mermaid
flowchart LR
    V["촬영 영상<br/>(ARCore Recorder)"] --> G["<b>범용</b> sf_object.sh<br/>17단계: 카메라·마스크·AI 형상 맞춤<br/>가우시안·PBR·부품·관절"]
    P["사진 1장<br/>+ 실측 크기·무게"] --> R["<b>범용</b> 사진 1장 경로<br/>강체"]
    P --> D["<b>변형</b> sf_deform.sh<br/>판 · 책 · 부피 · 속 빈 물체"]
    B["앞뒤 사진 2장<br/>+ 긴 변·두께"] --> K["<b>과자</b> snack/run_snacks.sh<br/>강체 + 봉지 누르기"]
    Q(("VLM<br/>Qwen3-VL-8B")) -. 종류·부품·재질·내용물 .-> G & R & D & K
    G --> A["Isaac Sim 5.1 자산<br/>USD / USDZ + 메쉬 glb"]
    R --> A
    D --> A
    K --> A
    A --> S["<b>호텔방</b> scene_compose.py<br/>한 장면에서 함께 시뮬레이션"]
```

| 파이프라인 | 실행 | 입력 | 물체 |
| --- | --- | --- | --- |
| **범용**(강체·관절) | `pipeline/general/sf_object.sh` | 촬영 영상, 또는 사진 1장 | 노트북, 로봇손, ZED 카메라 + 삼각대, Jetson Orin Nano, 협탁, 램프 |
| **변형** | `pipeline/deform/sf_deform.sh` | 사진 1장 | 팸플릿, 수첩, 패딩, 매트리스, 베개, 솜이불 |
| **과자** | `pipeline/snack/run_snacks.sh` | 물건마다 앞뒤 사진 2장 + 긴 변·두께 | 포테이토 크리스프, 크라운산도, M&M ([차이점](pipeline/snack/README.md)) |
| **호텔방 간소화** | `pipeline/hotel_scene/run_hotel.sh` | 물건마다 사진 1장 + 실측 크기·무게 | 위 두 스크립트로 물건 5개 → 호텔방 장면 |

## 폴더 구성

```
pipeline/
├── general/       범용(강체·관절): sf_object.sh, sf_demo.sh, tools/
├── deform/        변형: sf_deform.sh, tools/
├── hotel_scene/   호텔방 간소화: run_hotel.sh, run_scene.sh, tools/scene_compose.py
├── snack/         과자(앞뒤 사진 2장): run_snacks.sh, sf_object.sh, sf_deform.sh, tools/
├── common/        여러 파이프라인이 같이 쓰는 도구: tools/, merge_tools.sh
└── sf_config.example.sh
scenes/            장면 배치 파일 (hotel_room.json)
results/           물체별 최종 결과
docs/              단계별 코드 설명, 미리보기 그림
```

도구가 어느 파이프라인에 속하고 무엇을 하는지는 [pipeline/README.md](pipeline/README.md)에 있다.

## 실행

**준비**
1. `pipeline/sf_config.example.sh`를 `pipeline/sf_config.sh`로 복사하고 채운다: conda 환경, GPU 서버 주소, Isaac Sim 경로.
2. GPU 모델(SAM3, Hunyuan3D 2.1, Depth Anything 3, TRELLIS, Qwen3-VL-8B)은 서버에서 한 번에 하나씩 돈다(`/tmp/sf_srv.lock`). Isaac Sim은 로컬에서 한 번에 하나씩 돈다(`/tmp/sf_isaac.lock`).

**명령**
```bash
# 범용: 촬영 영상
bash pipeline/general/sf_object.sh <capture dir|zip> "laptop" <work dir>

# 범용: 사진 1장 강체 (실측 크기·무게)
SF_SIZE_MM=610,406,660 SF_MASS_KG=14.2 bash pipeline/general/sf_object.sh nightstand.jpg "nightstand" <work dir>

# 변형 물체
SF_SIZE_MM=1524,2019,318 SF_MASS_KG=40.2 bash pipeline/deform/sf_deform.sh mattress.jpg "mattress" <work dir>

# 과자: 앞뒤 사진 (사진 폴더에 <물체>_front.jpg, <물체>_back.jpg)
bash pipeline/snack/run_snacks.sh <photo dir> <work dir>

# 호텔방: 물건 5개 + 장면 (사진 폴더에 hotel_*.jpg)
bash pipeline/hotel_scene/run_hotel.sh <photo dir> <work dir>
```

| 입력 | 뜻 |
| --- | --- |
| 1번째 인자 | 사진 1장(.jpg/.png) 또는 촬영 폴더·zip |
| 2번째 인자 | 물체 이름: SAM3 분할 프롬프트, VLM 질문, 결과 파일 이름 |
| `SF_SIZE_MM=W,D,H` | 실측 크기(mm). 0이면 그 축은 AI 형상 비율 |
| `SF_MASS_KG`, `SF_MASS_SRC` | 실측 무게와 출처. 없으면 VLM이 추정 |
| `SF_BACK_PHOTO` | (과자) 같은 물체를 뒤집어 찍은 사진 |
| `SF_LONG_MM` | (과자) 실측 크기 대신 긴 변만(mm) |
| `SF_VIEW_DEPTH_MM` | (과자) 사진이 재지 못하는 카메라 방향 두께(mm). 없으면 VLM에게 묻는다 |

## 알려진 한계
- **관절:** 사진 1장으로는 관절을 잴 수 없다. 그래서 램프의 팔과 갓은 하나의 강체다.
- **조명:** 사진에 찍힌 조명(그늘)이 텍스처에 남는다. 매트리스 윗면 무늬와 협탁 칸·옆판이 그렇다.
- **부피 물체 강도:** VLM이 고른 "무엇처럼 눌리나"(섬유솜, 폼, 스프링 등)의 일반값을 쓴다. 베개는 섬유솜인데 폼으로 골랐다.
- **과자 두께:** 사진은 카메라 방향 두께를 재지 못한다. 과자 두께는 웹 단서와 사진으로 추정한 값이다.
- **과자 옆면:** 앞뒤 사진 어디에도 잘 안 보인 봉지 옆면은 봉지의 주된 색 한 가지로 칠한다.
- **봉지:** 봉지가 구겨지거나 안의 과자가 부서지지는 않는다. 포테이토 크리스프는 고무처럼 공기층만큼 눌렸다 돌아온다.
- **이불 걷기:** 이불을 손으로 걷는 동작은 Isaac Sim 5.1에서 시트가 뭉쳐서 하지 못한다. 그래서 장면은 걷어 둔 상태에서 시작한다.
