cd /data/jingfxiong/vllm_torch_compile
export CUDA_VISIBLE_DEVICES=4
export VLLM_LOGGING_LEVEL=DEBUG
# pytest tests/model_executor/model_loader/fastsafetensors_loader/test_fastsafetensors_loader.py -vs

# python examples/offline_inference/save_sharded_state.py \
# --model /data/jingfxiong/models--Qwen--Qwen3-32B \
# --output /data/jingfxiong/models--Qwen--Qwen3-32B-sharded \
# --tensor-parallel-size 1 

# python examples/offline_inference/basic/basic.py 2>&1 | tee default_cudagraph.log
python examples/offline_inference/basic/basic.py 2>&1 | tee single_full_lazy_cudagraph1.log