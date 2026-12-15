# pipeline/ 구성

[← 저장소 첫 화면](../README.md)

| 폴더 | 파이프라인 | 실행 | 전용 도구 |
| --- | --- | --- | --- |
| `general/` | **범용**(강체·관절): 촬영 영상 17단계, 또는 사진 1장 강체 | `general/sf_object.sh`, 물체별 동작은 `general/sf_demo.sh` | `general/tools/` |
| `deform/` | **변형**: 사진 1장 → 판(종이·천·이불), 책, 부피(베개·매트리스·쿠션), 속 빈 물체(패딩) | `deform/sf_deform.sh` | `deform/tools/` |
| `hotel_scene/` | **호텔방 간소화**: 사진 1장 + 실측 크기·무게로 위 두 스크립트를 돌린 뒤 한 장면에 배치 | `hotel_scene/run_hotel.sh`(물체 5개 + 장면), `hotel_scene/run_scene.sh`(장면만) | `hotel_scene/tools/scene_compose.py` |
| `common/` | 여러 파이프라인이 같이 쓰는 도구 | — | `common/tools/` |

- 설정 파일은 `sf_config.example.sh`를 `pipeline/sf_config.sh`로 복사해서 채운다. 세 파이프라인이 같이 쓴다.
- 도구들은 서로 이름으로 import하고(`sf_vlm`, `soft_shape`, `soft_fill` …), 서버도 한 폴더에서 돌린다. 그래서 스크립트는 시작할 때 `common/merge_tools.sh`로 네 폴더의 도구를 `pipeline/.tools/`에 모은 뒤 실행한다.

## 공통 도구 (`common/tools/`)
| 도구 | 하는 일 | 쓰는 곳 |
| --- | --- | --- |
| `sf_vlm.py` | 파이프라인의 VLM 하나(Qwen3-VL-8B, 서버 GPU) | 범용·변형 |
| `mask_one_sam3.py` | 사진 1장의 물체 마스크(SAM3) | 사진 1장 강체·변형 |
| `hunyuan_one.py`, `gen_hunyuan.py` | AI 형상(Hunyuan3D 2.1) | 범용·변형 |
| `hunyuan_paint.py` | 같은 사진으로 AI 텍스처(Hunyuan3D-Paint) | 사진 1장 강체·부피 |
| `depth_one_da3.py` | 사진 깊이(Depth Anything 3): 앞뒤 판정 | 사진 1장 강체·부피 |
| `soft_shape.py`, `closed_mesh.py` | 사진 카메라 맞춤, 실측 크기, 사진 + AI 텍스처, 시뮬용 닫힌 표면 | 사진 1장 강체·부피 |
| `sheet_traj_render.py` | 시뮬 메쉬 변형 영상 | 범용·변형 |
| `sim_clock.py` | Isaac 영상 1프레임 = 물리 1/30 s | 변형 시연·장면·강체 |
| `gpu_lock.py` | 서버 GPU 하나 잠금 | 범용 |
| `report/`, `eval/` | 메쉬 회전·보고 그림, 측정 도구 | 범용 |

## 변형 전용 (`deform/tools/`)
| 도구 | 하는 일 |
| --- | --- |
| `deform_prior.py` | 종류와 재질(VLM): 판은 무게·g/m²·흐늘거림, 부피는 무엇처럼 눌리나 → 숫자. 실측 무게 반영, 굽힘 보정 갱신 |
| `photo_holder.py`, `photo_clean.py` | 윤곽 안의 걸이·손을 VLM이 찾아 사진에서 지움 |
| `sheet_from_photo.py`, `sheet_mesh.py` | 판 시트: 네 모서리로 사진을 펴서 텍스처, 실측 크기 |
| `sheet_loft.py`, `quilt_cells.py`, `thick_render.py` | 두꺼운 판의 두께(AI 형상에서 잼), 누빔 칸, 두께 있는 판 그리기 |
| `cloth_demo.py` | 판 시연(막대에 걸치기, 흔들기, 두 사람이 펼쳐 덮기)과 굽힘 보정 띠 시험 |
| `soft_demo.py`, `soft_fill.py` | 부피 시연(들어 흔들기, 상자 올리기, 손 누르기), 눌릴수록 단단해지는 충전재 |
| `book_from_photo.py`, `book_demo.py` | 펼친 책·수첩: 속지를 한 장씩 넘김 |
| `gs_bind_sheet.py` | 촬영 영상 경로: 가우시안을 시트 삼각형에 묶어 같은 동작으로 렌더 |

## 범용 전용 (`general/tools/`)
촬영 영상 17단계와 사진 1장 강체를 맡는다. 단계별 설명은 [../docs/PIPELINE.md](../docs/PIPELINE.md)에 있다.

<details>
<summary><b>촬영 가져오기·프레임</b> (5개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `ingest_capture.py` | 촬영 데이터(프레임, ARCore 카메라 자세)를 한 형식으로 |
| `select_frames.py` | 선명하고 방향이 고르게 퍼진 프레임 고르기 |
| `object_states.py` | 촬영 중 물체 모양이 바뀐 프레임 찾기(뚜껑 열림 등) |
| `make_crops.py` | VLM·AI 형상용 물체 잘라낸 그림 |
| `vlm_crops.py` | VLM에게 보여 줄 여러 방향 사진 |

</details>

<details>
<summary><b>마스크</b> (5개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `sam_name_vlm.py` | SAM3가 찾을 수 있는 이름을 VLM에게 물음 |
| `masks_sam3.py` | 모든 프레임의 물체 마스크(SAM3) |
| `mask_hull.py` | 여러 뷰 마스크로 만든 합의 형상 |
| `masks_complete.py` | 빠진 부품이 있는 마스크 보완 |
| `hull_fill.py` | AI 형상에 없는 얇은 부분을 실루엣으로 보충 |

</details>

<details>
<summary><b>카메라</b> (5개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `arcore_ba.py` | ARCore 자세 + 실제 내부 파라미터로 번들 조정, 미터 단위 카메라 한 벌 |
| `cams_align.py` | 번들 조정 카메라를 맞춘 메쉬 좌표로 |
| `cams_rebundle.py` | 메쉬와도, 서로와도 맞는 카메라로 다시 조정 |
| `gs_flow_register.py` | 가우시안 렌더와 사진의 광류로 카메라 확인·보정 |
| `depth_da3.py` | 프레임별 깊이(Depth Anything 3) |

</details>

<details>
<summary><b>AI 형상 배치·맞춤</b> (7개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `place_init.py` | AI 메쉬를 마스크만으로 미터 좌표에 놓기 |
| `fit_object.py` | 마스크에 맞춰 형상 맞춤 |
| `fit_refine.py` | 실루엣으로 세밀하게 맞춤 |
| `frame_iou.py` | 프레임별 실루엣 IoU |
| `detail_score.py` | 후보 형상 중 안쪽 구조가 사진과 맞는 것 고르기 |
| `trellis_variant.py` | 맞춘 형상 + AI 겉모습을 TRELLIS 자산 하나로 |
| `support_flatten.py` | 받침에 닿은 면을 평평하게 한 충돌 메쉬 |

</details>

<details>
<summary><b>가우시안·텍스처</b> (11개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `make_views.py` | 학습 뷰(모든 프레임, 마스크, 카메라) |
| `object_gs.py` | 물체만의 3D 가우시안 학습 |
| `gs_to_scene.py` | TRELLIS 가우시안을 미터 좌표 3DGS로 |
| `gs_trim_to_mesh.py` | 표면에서 떨어진 가우시안 제거 |
| `gs_view_min.py` | 가우시안에 구워진 방 반사 제거 |
| `gs_despecular.py` | 어두운 광택면의 반사 정리 |
| `gs_cut_crease.py` | 경첩 접힌 선의 가우시안 제거 |
| `gs_render_views.py` | 가우시안을 구 둘레 가상 카메라로 렌더 |
| `photo_views.py` | 실제 프레임을 텍스처 굽기 대상으로 |
| `gs_bake_pbr.py` | 가우시안 겉모습을 PBR 메쉬로 굽기 |
| `gs_bake_backing.py` | 가우시안 뒤 받침 메쉬의 텍스처 |

</details>

<details>
<summary><b>평평한 면(판)</b> (7개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `flat_plates.py` | 평평한 면을 사진 텍스처 판으로 |
| `face_plate.py` | 주 평면(노트북 자판 둘레 등)을 텍스처 면으로 |
| `lid_plate.py` | 경첩 패널 안쪽 어두운 면 |
| `panel_back_ortho.py` | 경첩 패널 뒷면 텍스처 |
| `panel_thickness.py` | 경첩 패널 두께를 실루엣으로 측정 |
| `plate_ortho.py` | 평평한 면의 정사영 그림과 부품 높이 |
| `plates_usd.py` | 판을 Isaac 자산에 넣기 |

</details>

<details>
<summary><b>부품·관절</b> (18개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `object_profile.py` | 로봇이 움직일 수 있는 부품을 VLM에게 물음 |
| `segments_vlm.py` | 움직이는 부품의 마디 수(VLM) |
| `face_parts_vlm.py` | 주 평면 위 작은 부품 종류(VLM) |
| `sam3_parts.py` | 작은 부품 인스턴스(SAM3) |
| `parts_regularize.py` | 작은 부품 마스크를 깔끔한 모양으로 |
| `parts_fill_gaps.py` | 규칙 배열에서 SAM3가 놓친 부품 채우기 |
| `pressable.py` | 누를 수 있는 작은 부품(키, 버튼) |
| `keys_gs.py` | 키·버튼의 가우시안 |
| `parts_lift.py` | 여러 뷰의 부품을 맞춘 메쉬 위로 |
| `partfield_feats.py` | PartField 부품 특징 |
| `parts_phalanx.py` | 관절 부품을 마디로 나눔(손가락 등) |
| `parts_gs_split.py` | 가우시안을 부품별로 나눔 |
| `hinge_from_fit.py` | 맞춘 메쉬에서 경첩 측정 |
| `hinge_rebuild.py` | 경첩 주변 형상 다시 만들기 |
| `articulation_prior.py` | 관측할 수 없는 물성 사전값(VLM, 표시) |
| `build_articulated.py` | 경첩 + 작은 부품 물체의 Isaac 자산 |
| `build_parts_articulated.py` | 관절 부품 물체의 Isaac 자산 |
| `artic_colour_check.py` | 관절 자산 색을 실제 카메라로 확인 |

</details>

<details>
<summary><b>Isaac 자산·결과물</b> (3개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `gs_to_usdz.py` | 3DGS를 NuRec USDZ로 |
| `isaac_check.py` | Isaac Sim 확인(색 비교, 떨어뜨리기) |
| `export_final.py` | 최종 메쉬를 원점에 놓아 내보냄 |

</details>

<details>
<summary><b>시연</b> (2개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `hinge_demo.py` | 경첩 물체 시연 |
| `parts_demo.py` | 관절 부품 물체 시연 |

</details>

<details>
<summary><b>사진 1장 강체</b> (2개)</summary>

| 도구 | 하는 일 |
| --- | --- |
| `photo_rigid.py` | 사진 1장 강체의 Isaac 자산과 360° 렌더 |
| `vlm_weight.py` | 무게와 받침에 실린 무게 비율(VLM) |

</details>
