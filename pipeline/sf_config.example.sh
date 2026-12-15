# SimFoundry pipeline configuration: copy to sf_config.sh (next to sf_object.sh) and fill in. Sourced by sf_object.sh.
# Nothing here is about an object; it only says where the environments are (see README: setup).

# --- this machine (capture processing, fitting, TRELLIS, Isaac Sim) ---
SF_PY=$HOME/miniforge3/envs/simfoundry/bin/python                 # env "simfoundry" (envs/simfoundry.yml)
SF_PY_TRELLIS=$HOME/miniforge3/envs/trellis/bin/python            # env "trellis" (envs/trellis.yml)
SF_PY_PARTFIELD=$HOME/miniforge3/envs/partfield/bin/python        # env "partfield" (envs/partfield.yml)
SF_TRELLIS=$HOME/ext/TRELLIS                                      # git clone https://github.com/microsoft/TRELLIS
SF_3DGRUT=$HOME/ext/3dgrut                                        # git clone https://github.com/nv-tlabs/3dgrut (with its .venv)
SF_ISAAC=$HOME/isaacsim/python.sh                                 # Isaac Sim 5.x standalone: its python.sh
SF_SIMFOUNDRY=$HOME/Projects/SimFoundry                           # SimFoundry package + deps/ (Hunyuan3D-2.1, articulate-anything/PartField)

# --- GPU server (SAM3, Hunyuan3D, Gaussian training, VLM) over ssh; one job at a time ---
SF_SERVER=user@gpu-server                                         # ssh user@host
SF_PORT=22
SF_SRV_WORK=sf_runs                                               # work dirs on the server (relative to its home)
SF_SRV_TOOLS=sf_tools                                             # this checkout's tools are synced here at every run
SF_SRV_SIMFOUNDRY='$HOME/Projects/SimFoundry'                     # paths on the server: single quotes (expanded there)
SF_SRV_PY='$HOME/miniforge3/envs/simfoundry/bin/python'           # env "simfoundry" (SAM3, VLM: Qwen3-VL-8B)
SF_SRV_PY_GS='$HOME/miniforge3/envs/da3/bin/python'               # env "da3" (gsplat Gaussian training)
SF_SRV_PY_HY='$HOME/miniforge3/envs/hunyuan/bin/python'           # env "hunyuan" (Hunyuan3D-2.1 shape)
