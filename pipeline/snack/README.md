# 과자 파이프라인 (`pipeline/snack/`)

과자 봉지를 휴대폰으로 **앞면과 뒷면 한 번씩** 찍은 사진 2장에서 Isaac Sim 자산(메쉬 + 3DGS)을 만든다. 범용 사진 1장 경로(`general/sf_object.sh`)와 변형 경로(`deform/sf_deform.sh`)를 바탕으로 하고, 다른 파이프라인은 그대로 둔다. 실행할 때 다른 파이프라인의 도구를 모두 모은 뒤 `snack/tools/`를 위에 덮어 `snack/.tools/`에서 돌린다(`merge_tools.sh`).

```bash
bash pipeline/snack/run_snacks.sh <사진 폴더> <작업 폴더>
```

## 범용 경로와 다른 점
| 단계 | 하는 일 | 도구 |
| --- | --- | --- |
| 뒷면 사진 | `SF_BACK_PHOTO`: 뒤집어 찍은 사진. 앞면 카메라를 책장 넘기듯 뒤집은 카메라로 맞추고, 앞면이 못 본 곳을 칠한다 | `sf_object.sh`, `soft_shape.py` |
| 마스크 메우기 | SAM3가 봉지 가장자리의 인쇄 그림(초콜릿 조각)을 다른 물체로 보고 뺀 곳 중, 배경색과 다른 곳을 메운다 | `mask_close.py` |
| AI 형상 구멍 | 관통 구멍이 윤곽의 0.5 %를 넘으면 다른 시드(최대 4개)로 다시 만들어 가장 적은 것을 쓴다 | `shape_holes.py` |
| 두께 | 사진은 카메라 방향 두께를 재지 못한다. `SF_VIEW_DEPTH_MM`, 없으면 VLM에게 묻는다. AI가 휘게 만든 봉지는 펴서 몸통 두께로 맞춘다 | `vlm_view_depth.py`, `soft_shape.py` |
| 카메라 | 위에서 바로 내려다본 사진(89°)까지 찾는다 | `soft_shape.py` |
| 안 보인 면 | 어느 사진에도 잘 안 보인 면(봉지 옆면)은 AI가 지어낸 무늬 대신 물체의 주된 색 | `soft_shape.py` |
| 가우시안 | TRELLIS에는 앞면만 주고, 색은 메쉬 텍스처에서 가져온다(뒷면 그림이 앞면에 섞이지 않게) | `gs_color_from_mesh.py`, `gs_to_scene.py`, `gs_render_views.py` |
| 봉지 내용물 | 밀봉 봉지면 VLM에게 안에 든 것·단단함·채움 정도를 묻는다. 손가락은 공기층까지만 들어가고, 꽉 차고 단단하면 강체 | `deform_prior.py`, `soft_demo.py` |

## 입력
| 입력 | 뜻 |
| --- | --- |
| `SF_BACK_PHOTO` | 뒷면 사진(선택) |
| `SF_LONG_MM` | 긴 변(mm). 실측 크기(`SF_SIZE_MM`)가 없을 때 |
| `SF_VIEW_DEPTH_MM` | 카메라 방향 두께(mm). 없으면 VLM |
| `SF_PY_GSPLAT` | gsplat이 있는 python(가우시안 360° 영상). `sf_config.sh`에 없으면 `SF_PY` |
