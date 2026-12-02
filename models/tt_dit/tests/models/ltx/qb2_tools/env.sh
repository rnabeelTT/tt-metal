cd /home/raahem/FORK-tt-metal
source python_env/bin/activate
export TT_METAL_HOME=/home/raahem/FORK-tt-metal PYTHONPATH=/home/raahem/FORK-tt-metal ARCH_NAME=blackhole
export LTX25_ROOT=$(ls -d /home/raahem/.cache/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/*)
# no converted-weight cache (disk): set TT_DIT_CACHE_DIR to enable
