# 파이프라인 상세 (코드 수준)

[← 저장소 첫 화면](../README.md) · [도구별 역할](../pipeline/README.md)

**목차**
- [0. 범용 파이프라인 — 촬영 영상 경로](#0-범용-파이프라인-sf_objectsh--촬영-영상-경로-노트북-로봇손-zed-jetson)
- [1. 사진 1장 경로 (호텔방 간소화)](#1-사진-1장-경로-호텔방-간소화-파이프라인--코드-수준)
  - [입력](#입력-환경-변수)
  - [A. 변형 물체](#a-변형-물체-sf_deformsh-사진-이름-작업폴더-매트리스베개이불)
  - [B. 강체 (사진 1장)](#b-강체-sf_objectsh-사진-이름-작업폴더-사진-1장-경로-협탁램프)
  - [C. 장면](#c-장면-bash-pipelinehotel_scenerun_scenesh-sceneshotel_roomjson-출력폴더---seconds-8)
  - [실행과 걸리는 시간](#실행과-걸리는-시간)
- [2. 과자 파이프라인 — 앞뒤 사진 2장](#2-과자-파이프라인-pipelinesnack--앞뒤-사진-2장-포테이토-크리스프크라운산도mm)

코드는 `pipeline/` 아래에 있다. 이 문서의 `tools/<도구>`는 `pipeline/{common,general,deform,hotel_scene,snack}/tools/` 중 한 곳에 있다(어느 폴더인지는 [pipeline/README.md](../pipeline/README.md)).
경로는 네 가지다.
- **범용 파이프라인**(`pipeline/general/sf_object.sh`): 휴대폰 촬영 영상(ARCore Recorder)으로 강체·관절 물체를 만든다. 사진 1장 경로도 있다.
- **변형 파이프라인**(`pipeline/deform/sf_deform.sh`)
- **호텔방 간소화 파이프라인**(`pipeline/hotel_scene/run_hotel.sh`): 사진 1장 + 실측 크기·무게로 위 두 스크립트를 돌린 뒤, `scene_compose.py`로 장면을 꾸민다.
- **과자 파이프라인**(`pipeline/snack/run_snacks.sh`): 앞뒤 사진 2장 + 긴 변·두께. 사진 1장 경로를 바탕으로 한 과자용 스크립트·도구(`pipeline/snack/`)로 돌린다.

## 0. 범용 파이프라인 `sf_object.sh` — 촬영 영상 경로 (노트북, 로봇손, ZED, Jetson)
| 단계 | 하는 일 |
| --- | --- |
| 1 | 촬영 데이터 가져오기(`ingest_capture.py`): 프레임, ARCore 카메라 자세 |
| 2 | 프레임 고르기 1차: 선명하고, 방향이 고르게 퍼진 후보 |
| 3 | 후보 프레임의 SAM3 마스크(서버) |
| 4 | 프레임 고르기 2차: 물체 전체가 보이는 프레임 |
| 5 | 미터 단위 카메라 한 벌: ARCore + 번들 조정 |
| 6 | 쓰는 모든 프레임(근접 촬영 포함)의 SAM3 마스크(서버) |
| 7 | AI 메쉬: 물체 전체가 가장 잘 보이는 프레임으로 Hunyuan3D 2.1(서버) |
| 8 | 시각 껍질(visual hull)로 AI 형상 후보마다 배치. 물체 상태가 다른 프레임은 빼고, 부품이 빠진 마스크는 보완 |
| 9 | 관측 맞춤(거칠게 → 세밀하게): 사진과 가장 잘 맞는 후보를 고름 |
| 10 | 학습 뷰: 모든 프레임, SAM3 마스크, 맞춘 형상으로 카메라 다시 번들 조정 |
| 11 | AI 가우시안: 맞춘 형상 위에 TRELLIS |
| 12 | 실제 프레임으로 가우시안 미세조정(서버): 전체 프레임 → 근접 촬영 정합 → 전부 |
| 13 | 실제 프레임으로 PBR 메쉬 텍스처 굽기 |
| 14 | Isaac 자산: NuRec USDZ(가우시안 + 충돌 메쉬) |
| 15 | Isaac Sim 확인: 실제 카메라 색 비교, 떨어뜨리기 시험 |
| 16 | 상호작용 자산: 움직이는 부품(VLM, 사진) → 부품 분할(SAM3 + 뷰) → 관절(측정) + 물성 사전값(VLM, 표시) → Isaac 자산(usd). 물체별 동작은 `sf_demo.sh` |
| 17 | 결과물: 원점에 놓은 메쉬(y 위), 메쉬와 Isaac 자산의 360° 렌더 |

물체에 대한 사전 정보는 VLM(Qwen3-VL-8B)에게 묻는다. 움직이는 부품, 개수, 링크, 앞면의 작은 부품, 물성 사전값이 여기에 든다. 나머지는 측정한다.

## 1. 사진 1장 경로 (호텔방 간소화 파이프라인) — 코드 수준
모든 물체가 같은 스크립트로 처음부터 끝까지 돈다. 물체 이름으로 갈라지는 코드는 없다.
물체마다 다른 입력은 사진 1장, 이름(SAM3 프롬프트이자 VLM이 부르는 이름), 실측 크기·무게(환경 변수)뿐이다.
- 계열은 둘로 나뉜다.
  - 변형 물체: `sf_deform.sh`
  - 강체·관절: `sf_object.sh`(사진 1장 경로)
- 장면은 두 스크립트의 결과를 읽는 `tools/scene_compose.py`가 만든다.
- 설정은 `sf_config.sh`에 있다: 서버 주소·포트, conda 환경(`SF_SRV_PY`=simfoundry, `SF_SRV_PY_HY`=hunyuan), `SF_ISAAC`(Isaac 5.1 python.sh).
- 실행 장소
  - 서버(GPU 모델: SAM3, Hunyuan3D, DA3, Qwen3-VL): `flock /tmp/sf_srv.lock`로 한 번에 하나씩 돈다.
  - 로컬: Isaac은 `flock /tmp/sf_isaac.lock`로 한 번에 하나씩 돈다. 나머지(numpy/trimesh/open3d)는 그냥 돈다.
- `sf_object.sh`는 시작할 때 `tools/*.py`를 모두 서버로 올린다. `sf_deform.sh`는 단계마다 필요한 파일만 올린다.

### 입력 (환경 변수)
| 변수 | 뜻 | 호텔 물건 |
| --- | --- | --- |
| 1번째 인자 | 사진 1장(.jpg/.png). 촬영 폴더를 주면 다중 프레임 경로를 탄다(이번엔 안 씀) | `hotel_*.jpg` |
| 2번째 인자 | 물체 이름. SAM3 프롬프트, VLM 질문, 결과 파일 이름으로 쓴다 | "mattress", "pillow", "down comforter", "nightstand", "lamp" |
| `SF_SIZE_MM=W,D,H` | 실측 크기(mm). 0이면 그 축은 AI 형상 비율을 따른다. 판은 W=사진 가로, D=사진 세로 | 상품 페이지 값 |
| `SF_MASS_KG`, `SF_MASS_SRC` | 실측 무게와 출처. 없으면 VLM 추정 | 매트리스·이불·협탁·램프 |
| `SF_KIND` | 종류를 직접 준다(이번엔 안 씀. VLM이 고른다) | — |

### A. 변형 물체 `sf_deform.sh <사진> <이름> <작업폴더>` (매트리스·베개·이불)
결과는 `<작업폴더>/deform/`(중간 결과)과 `<작업폴더>/final/`(최종)에 생긴다. 로그 줄의 머리말(`[d1]` 등)이 단계 이름이다.

**공통 앞부분**
1. **[d1] 종류·재질(VLM)**: `tools/deform_prior.py '<이름>' prior.json <사진>`, 서버, Qwen3-VL-8B(`sf_vlm.ask`).
   - 첫 질문: 종류를 `KINDS`(paper, book, card, thin cloth, thick cloth, rubber sheet, duvet)와 `VOLUME`(padded garment, cushion, plush toy, pillow, mattress) 중에서 고르거나 'rigid'라고 답하게 한다. 'rigid'면 스크립트가 끝난다("use sf_object.sh").
   - 두 번째 질문 `vlm_material()`
     - 판: `weight_g`, `gsm`, `limp`(1–5).
     - 두꺼운 판(duvet): 판 항목에 더해 `loft`(1–5), `quilting`(box/channel/none), `edge`(piped/gusset).
     - 채운 부피(pillow, mattress, cushion, plush toy): `weight_g`, `fill`을 묻는다. `fill`은 무엇처럼 눌리나를 `FILLS`에서 고르게 한다: loose down 1.5 kPa, fibre fill 3k, soft foam 15k, firm foam 40k, springs 100k, dense rubber 300k(일반값). 이 값이 영률이 된다. 12-15 (4)부터 종류 표를 쓰지 않는다.
     - 속 빈 부피(padded garment): `limp`(1–5).
   - 판의 숫자는 아직 종류별 표(`KINDS`, `RANGE`)에서 고른 범위 안에서 1–5를 로그 보간한다. 3이면 그 종류의 기본값이다.
   - 채운 부피는 `FILL`(마찰 0.6, 푸아송비 0.3) + VLM 영률 + 무게다. 무엇을 할지(`demo`: load 등)만 종류에서 가져온다.
   - `--measured prior.json <kg> <출처>`: 실측 무게가 VLM 무게를 대신한다(`mass_kg`, `mass_source`).
   - 결과는 `deform/prior.json`이다: `{deformable, kind, volume, material{...}, vlm_answer}`.
2. **[d1b] 걸이 지우기**: `photo_holder.py`(VLM)가 윤곽 안에 걸이나 손이 보이는지 묻는다. 있으면 `mask_one_sam3.py --pieces 1`로 마스크를 따고 `photo_clean.py`(OpenCV inpaint)로 지운다. 이후 단계는 지운 사진(`PIMG`)을 쓴다. 호텔 물건은 모두 'none'이었다.

**분기 1: 채운 부피 / 속 빈 부피** (`prior.json`의 volume=true. 매트리스·베개)
3. **[d2] 형상·텍스처**
   - `mask_one_sam3.py photo.png photo_mask.png --prompt <이름>`: 점수가 가장 높은 개체, 가장 큰 조각, 구멍 메움.
   - `hunyuan_one.py`(Hunyuan3D 2.1): 마스크로 자른 RGBA 1024 px → `hy/shape.glb`.
   - `hunyuan_paint.py`(Hunyuan3D-Paint 2.1): 같은 형상에 같은 사진 조건으로 여러 방향 이미지를 만들어 굽는다 → `hy/shape_paint.glb`. 속 빈 물체는 건너뛴다.
   - `depth_one_da3.py`(Depth Anything 3): 사진 깊이 → `photo_depth.npz`. 앞뒤 판정에 쓴다.
   - `soft_shape.py shape.glb <사진> <마스크> deform/shape --size-mm W,D,H --paint ... --depth ... --atlas 1`(로컬)
     - 단순화: AI 형상을 줄인다.
     - 카메라: 수직축 회전 × 카메라 높이 격자를 윤곽 IoU로 찾고, 원근·롤까지 Nelder-Mead로 다듬어 윤곽과 안쪽 모서리(서랍 앞판 등)가 사진 모서리에 오게 한다.
     - 앞뒤: yaw와 yaw+180 중 사진 깊이와 형상 깊이의 순위 상관이 큰 쪽을 고른다(`shape.json` front_back).
     - 크기: H는 형상의 수직, W·D는 수평 두 변이다(큰 것끼리). 축마다 배율을 준다(`scale_per_axis`).
     - 색: xatlas로 펼친다. 사진이 실제로 보는 텍셀(가리지 않음, 마스크 안, 카메라를 향함)은 사진 색이다. 가중치는 clip((|cos|−graze 0.3)/0.2). 나머지는 Paint 텍스처를 사진 팔레트에 맞춰 쓰고, 둘 사이는 부드럽게 잇는다. 오목한 곳(32방향 광선 가운데 0.5·RAD를 넘게 열린 비율 < 75%)은 같은 방향을 보는 가장 가까운 사진 색(중앙값)으로 바꾼다.
     - 작은 구멍(둘레 < 반지름/4)을 메운다.
     - `closed_mesh.closed()`: 복셀을 채운 뒤 marching cubes로 시뮬용 닫힌 표면 `Vc, Fc`를 만든다(8000면).
     - 결과: `shape.npz`(V y위, F, UV, Vc, Fc, volume), `shape_tex.png`, `shape.json`, `photo_fit.jpg`.
4. **[d4a] (속 빈 물체만)** `deform_prior.py --area`로 g/m²를 구하고, `cloth_demo.py --calib`으로 굽힘을 보정한다(분기 2의 5번과 같다).
5. **[d4] Isaac 시연** `soft_demo.py deform/shape prior.json deform --scene <SCN>`
   - SCN: `mass_kg` > 10이면 press(손으로 들 수 없음), 아니면 `material.demo`(베개 load), 그것도 없으면 lift.
   - 물체: PhysX 부피 변형체(FEM, 육면체 해상도 `--hex`, press는 칸 ≤ 5 cm). 재질은 `add_deformable_material(density=무게/부피, youngs, poisson, friction)`이다. 감쇠는 `elasticityDamping` = 손실 0.2 / 자기 고유진동수.
   - load: 윗면 크기의 45% 상자(2 kg × 3, 1.8 s 간격)를 내려놓는다.
     - 상자 아래 깊이는 `tools/soft_fill.py`의 비선형 스프링으로 계산한다. 응력 = E·e·0.25/(1−e)²이고, E는 높이 절반에서의 할선 계수다. 감쇠는 임계의 0.3이다.
     - 상자 면 아래 윗층 노드를 kinematic target으로 그 깊이만큼 내린다. 떨어뜨린 동적 상자는 노드를 뚫고 지나가서 이렇게 한다.
   - press: 손바닥(10×18 cm) 아래 윗면 노드를 kinematic target으로 높이의 35%까지 눌렀다 뗀다. 가운데를 한 번, 모서리 가까이를 한 번 누른다.
   - 시간: `sim_clock.Clock`. 물리 단계로 시간을 세고 렌더가 더한 시간을 빼서, 영상 1프레임 = 물리 1/30 s가 되게 한다.
   - 결과: `soft.usda`, `demo.mp4`(카메라 2대), `traj.npz`(프레임별 정점).

**분기 2: 판** (이불. 팸플릿·수첩도 이 길이다)
3. **[d2] 시트** `sheet_from_photo.py <사진> deform/sheet --mask photo_mask.png --size-mm W,H --flat-rect <0|1> --max-spacing-mm <휨길이/3>`
   - 네 모서리로 호모그래피를 구해 사진을 펴서 텍스처로 쓴다. 크기는 실측이다(없으면 표준 종이 크기 사전값).
   - duvet은 `flat='rect'`라 직사각형으로 본다. 직사각형이 아니면 윤곽 모드.
   - 결과: `sheet.npz`(V, F, UV, thickness, spacing), `sheet.glb`, `sheet.json`(corners_px).
   - `deform_prior.py --area`: 실측 무게 / 면적 → g/m²(이불 392 g/m²).
4. **[d2b] 두께** (`thick_render.THICK_MIN` 이상인 두꺼운 판)
   - `hunyuan_one.py`로 같은 사진·마스크의 AI 형상을 만든다.
   - `sheet_loft.py`: 시트의 각 점을 사진 픽셀로, 다시 AI 형상 앞면 같은 자리로 옮긴 뒤 얇은 축으로 광선을 쏘아 앞−뒤 = 두께를 잰다. AI 단위는 시트 실측 W·H로 m로 바꾼다. 95%를 `thickness_m`으로 쓰고 종류 범위 t로 자른다(VLM 값은 `thickness_vlm_m`으로 남긴다). 가장자리가 piped면 칸 반 폭 안에서 이음선 두께로 오므린다. → `loft.npz`.
   - loft가 없고 quilting이 있으면 `quilt_cells.py`가 펴진 텍스처에서 박음질 주기를 잰다.
5. **[d4a] 굽힘 보정**(최대 8회): `cloth_demo.py sheet prior.json calib --calib 1 --engine <surface|pbd>`
   - 같은 간격의 띠를 받침 끝에 걸쳐 휨 길이를 잰다(Peirce).
   - `deform_prior.py --update`: 목표 휨 길이(`bending_length_m`)가 될 때까지 bend ×(목표/측정)³. 한계에 걸리면 반복 횟수를 늘린다.
   - `demo`가 shake/cover이면 surface(장면용)와 pbd(덮기용) 둘 다 보정한다.
6. **[d4] Isaac 시연** `cloth_demo.py sheet prior.json deform --scene cover`
   - cover: PBD 입자 천이다(5.1에서 공기 저항은 여기에만 있다).
     - 입자 rest offset = max(0.5·간격, 두께/2).
     - 공기: drag = 입자질량·g / 종단속도. 평판이 정면으로 떨어지는 종단속도 = √(2·면밀도·g/(ρ·Cd)), Cd 1.17. lift = 0.85·drag.
     - 두 손: 폭이 팔 범위 1.4 m보다 넓으면 두 사람이 가까운 쪽 두 모서리를 잡는다. 손은 PhysxAutoAttachment로 붙이고, 충돌 거르기(offset = rest offset + 간격)로 손이 잡은 천을 밀어내지 않게 한다.
     - 손 경로: `hands_at(t)`가 물리 단계마다 따라간다. 0.5 s에 1 m 올리며 0.37 m 당기고, 1 s에 내리며 물러난다.
   - bar(팸플릿): 둥근 막대에 걸친다.
   - 결과: `cloth.usda`, `demo.mp4`, `traj.npz`. 이불 늘어남은 `[cloth] stretch at the end`로 찍힌다.
   - 그리기: `thick_render.slab_points()`로 한 장의 시뮬 면을 두께만큼 양쪽으로 띄워 판으로 그린다.

**공통 뒷부분**
7. **[d6] 메쉬 영상**: `sheet_traj_render.py <sheet|shape> traj.npz mesh_demo.mp4`. 회색 면에 모서리 선을 그리고, 같은 카메라를 쓴다.
8. **결과물(ffmpeg, libx264)**
   - `final/<이름>_sim_and_mesh.mp4`: 위는 Isaac, 아래는 메쉬.
   - `<이름>_mesh_deform.mp4`
   - `<이름>_cloth_demo.mp4`

### B. 강체 `sf_object.sh <사진> <이름> <작업폴더>` 사진 1장 경로 (협탁·램프)
단계 번호는 다중 프레임 경로와 같은 번호를 쓴다(1, 3, 7, 9, 16, 14, 17). 단계마다 걸린 시간은 `timing.log`에 남는다.
- **1**: 사진 → `photoviews/000000.png`(EXIF 회전 반영).
- **3**: `mask_one_sam3.py` → `photo_mask.png`.
- **7**: `hunyuan_one.py` + `hunyuan_paint.py` + `depth_one_da3.py`(서버).
- **9**: `soft_shape.py`. 변형 물체와 같은 도구이고, 결과는 `<작업폴더>/shape/`에 생긴다.
- **16**: `object_profile.py`(VLM: 움직이는 부품, 몸체 이름 등. 사진 1장으로는 관절을 만들지 않는다)와 `vlm_weight.py`(VLM 무게, 받침 무게 비율 `base_share`) → `artic/mass.json`. 실측 무게가 있으면 그 값을 쓴다.
- **14**: `photo_rigid.py shape artic/mass.json isaac_photo`(Isaac)
  - 강체: 시각 메쉬 + 볼록 분해 충돌, 질량을 넣고, 무게중심은 base_share로 받침 쪽에 내린다.
  - 시연: 탁자에 3 cm 위에서 내려놓는다. 손으로 밀지 않는다(`--push 0` 기본).
  - 360° 회전 렌더(경로 추적).
  - 결과: `rigid.usda`, `rigid.json`(mass_kg, centre_of_mass_mm), `demo.mp4`, `turn360.mp4`, `traj.npz`.
- **17**: `export_final.py`(바닥 중심을 원점으로) → `final/<이름>_mesh_final.glb`, `report/turntable.py`(메쉬 회전 gif·8방향 사진), `sheet_traj_render.py`(메쉬 영상).
  - `<이름>_render_360.mp4`
  - `<이름>_sim_and_mesh.mp4`: 위는 Isaac 360°, 아래는 메쉬.

### C. 장면 `bash pipeline/hotel_scene/run_scene.sh scenes/hotel_room.json <출력폴더> --seconds 8`
- `load()`: 각 물체의 `wd`에서 파이프라인 결과를 그대로 읽는다.
  - 부피: `deform/shape/shape.npz` + `prior.json`. Vc로 cook하고, 텍스처 메쉬가 노드를 따라간다.
  - 판: `deform/sheet/sheet.npz` + 보정된 bend.
  - 강체: `shape/shape.npz` + `isaac_photo/rigid.json`.
- 배치(JSON)
  - `furniture`: 사진 없는 일반 크기 상자. 침대 받침은 `fit:mattress+0.04`, 헤드보드는 `beside`/`side`/`align`.
  - `objects`: `on`(위에 놓기, `at` −1..1), `beside`(바닥에 옆으로), `turn_deg` 또는 `face`(+x/−x/+y/−y). `face`는 사진이 본 정면, 곧 AI 형상 앞면(+z, 장면에서는 −y)을 그 방향으로 돌린다. 협탁은 +x(침대 발치).
  - `above`: 그 물체들 위에서 시작한다(이불이 베개 위로).
- actions
  - `fold`: 이불 발치 절반을 머리 쪽으로 걷어 둔 채 시작한다. 경첩을 따라 노드를 옮겨 놓는다.
  - `jump`: 60 kg 사람, 두 발은 캡슐이다. 포물선으로 뛰고, 착지 깊이는 `soft_fill.landing()`, 서 있는 깊이는 `soft_fill.depth()`로 구한다(매트리스 E·발 면적·높이). 발 밑 매트리스 노드를 그만큼 누른다. 이불 위에 내릴 때는 발 밑 이불 높이를 재서 그 위에 선다.
- 렌더: 경로 추적, 카메라 2대. H.264로 저장한다(mp4v는 브라우저·노션에서 재생되지 않는다).
- 결과: `scene.mp4`, `scene_final.jpg`, `scene.usda`, `scene.json`.

### 실행과 걸리는 시간
물건 5개와 장면을 차례로 돌린다: `bash pipeline/hotel_scene/run_hotel.sh <사진 폴더> <작업 폴더>`.
변형 3개는 4.3 / 4.3 / 9–12분, 강체 2개는 각 4.5분, 장면은 1.4분 걸린다.

## 2. 과자 파이프라인 `pipeline/snack` — 앞뒤 사진 2장 (포테이토 크리스프·크라운산도·M&M)
`bash pipeline/snack/run_snacks.sh <사진 폴더> <작업 폴더>`. 사진 폴더에는 `<물체>_front.jpg`, `<물체>_back.jpg`가 있다. 스크립트는 `snack/merge_tools.sh`로 모든 도구 위에 `snack/tools/`를 덮은 `snack/.tools/`에서 돈다.

### 입력 (환경 변수)
- `SF_BACK_PHOTO`: 뒤집어 찍은 사진.
- `SF_LONG_MM`: 긴 변(mm). 포테이토 85 mm(짐작), 산도 79 mm·M&M 84 mm(같은 사진에서 포테이토와 비교).
- `SF_VIEW_DEPTH_MM`: 카메라 방향 두께(mm). 없으면 `vlm_view_depth.py`가 VLM에게 긴 변과 사진을 주고 묻는다.
- `SF_MASS_KG`: 포장 표기(포테이토 15 g, 산도 20 g). 없으면 VLM(M&M 14 g).

### A. 강체 `snack/sf_object.sh <앞면 사진> <이름> <작업폴더>`
- **1**: 앞면 → `photoviews/000000.png`, 뒷면 → `photoviews/back.png`(EXIF 회전 반영), 서버에 올림.
- **3**: SAM3 마스크. 이름(상품명)을 모르면 `sam_name_vlm.py`가 VLM에게 보이는 모양의 일반 명사를 받아 다시 묻는다. 뒷면도 같다.
  - `mask_close.py`: 닫기(마스크 크기의 8 %)와 구멍 채우기로 더해지는 곳 중, 마스크 바깥 띠의 배경색(Lab 중앙값)과 25 넘게 다른 곳만 메운다. M&M 앞면에서 SAM3가 뺀 초콜릿 조각(마스크의 1 %)이 돌아왔다.
- **7**: Hunyuan3D 형상을 시드 0부터 만들고 `shape_holes.py`로 관통 구멍을 잰다. 0.5 %를 넘으면 다음 시드로, 최대 4개 중 가장 적은 것을 쓴다. 그다음 Hunyuan3D-Paint와 Depth Anything 3.
- **9**: `soft_shape.py`
  - 앞면 카메라: 윤곽 IoU + 안쪽 모서리 거리. 격자는 위에서 85°까지, 다듬기는 89°까지.
  - 뒷면 카메라: 앞면 카메라를 책장 넘기듯 뒤집은 것(`diag(-1,1,-1)·R`)에 화면 회전·원근만 맞춘다.
  - 크기: 긴 변을 맞추고, 카메라 방향 축이 가장 얇은 축이면 `SF_VIEW_DEPTH_MM`을 쓴다. AI가 휘게 만든 봉지는 위아래 광선으로 중간면을 재서 빼고(평평하게), 몸통 두께(98 %)를 그 값에 맞춘다.
  - 텍스처: 앞뒤 사진 중 더 정면으로 본 쪽. 어느 사진도 잘 보지 못한 면(가중치 < 0.5)은 사진의 주된 색(k-means 최대 군집) 한 가지다. 산도 옆면이 22 %였다.
- **11**: TRELLIS 가우시안(앞면 사진만) → `gs_to_scene.py`(공분산 Σ' = MᵀΣM을 정확히 변환) → 표면 밖 정리 → `gs_color_from_mesh.py`(가장 가까운 표면점의 텍스처 색, SH 나머지는 0).
- **16, 14**: VLM 무게와 Isaac 강체, 360° 렌더(사진 1장 강체와 같다).
- **17**: `final/`에 메쉬 glb, `*_gaussians.ply`·`*.usdz`, 가우시안 360° 영상(`gs_render_views.py --orbit`).

### B. 봉지 누르기 `snack/sf_deform.sh <앞면 사진> <이름> <작업폴더>`
- `deform_prior.py`: 종류가 밀봉 봉지면 VLM에게 안에 든 것, 단단한지, 얼마나 찼는지(1–5)를 묻는다. 공기층 비율은 채움 5→1에 5 / 15 / 30 / 45 / 60 %다. 꽉 차고(5) 단단하면 `deformable=false`라 강체로 둔다(산도, M&M).
- `soft_demo.py` press: 물체가 손바닥 2개보다 작으면 18 mm 손가락으로 누른다. 내용물이 단단하면 깊이를 공기층 × 높이까지로 막는다. 누르기 목표는 내려앉은 뒤의 노드 위치에서 잡고, 접촉 거리는 짧은 변의 10 %(2–20 mm)다.
- 포테이토 크리스프: "크래커, 단단함, 4/5" → 공기 15 %, 2 mm 눌리고 1 mm 남는다.

### 실행과 걸리는 시간
강체 하나가 3–6분(시드를 더 만들면 길어진다), 봉지 누르기가 5분이다. 과자 3개와 누르기를 모두 돌리면 20분쯤 걸린다.

