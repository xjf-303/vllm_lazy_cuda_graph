# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
# sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
sampling_params = SamplingParams(temperature=0.0)
model_path_8B="/dev/shm/models--Qwen--Qwen3-8B"#"/data/jingfxiong/models--Qwen--Qwen3-8B"
model_path_32B="/dev/shm/models--Qwen--Qwen3-32B"#"/data/jingfxiong/models--Qwen--Qwen3-32B"
model_apth_125m="/data/jingfxiong/opt-125m"

def main():
    # experiment for load_model.
    # llm = LLM(model=model_path_8B,load_format="instanttensor",gpu_memory_utilization=0.6,enforce_eager=True)
    # llm = LLM(model=model_path_8B,gpu_memory_utilization=0.6,enforce_eager=True)
    # llm = LLM(model=model_path_8B,load_format="runai_streamer",gpu_memory_utilization=0.6,enforce_eager=True)
    # llm = LLM(model=model_path_32B,gpu_memory_utilization=0.9,enforce_eager=True)
    # llm = LLM(model=model_path_32B,load_format="instanttensor",gpu_memory_utilization=0.9,enforce_eager=True)
    # llm = LLM(model=model_path_32B,load_format="runai_streamer",gpu_memory_utilization=0.9,enforce_eager=True)
    # llm = LLM(model="/data/jingfxiong/models--Qwen--Qwen3-32B-sharded",load_format="runai_streamer_sharded",gpu_memory_utilization=0.9,enforce_eager=True)
    # llm = LLM(model="/data/jingfxiong/models--Qwen--Qwen3-8B-sharded",load_format="runai_streamer_sharded",gpu_memory_utilization=0.6,enforce_eager=True)

    #experiment for lazy_cuda_graph
    # llm = LLM(model=model_path_8B,gpu_memory_utilization=0.6,compilation_config={
    #         "cudagraph_mode":"FULL"})
    llm = LLM(model=model_path_8B,gpu_memory_utilization=0.6,compilation_config={
            "use_delay_cudagraph_capture": True,"cudagraph_mode":"FULL_AND_PIECEWISE"},)#FULL_AND_PIECEWISE

    # Generate texts from the prompts.
    # The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
